"""Tests for the Flet tabbed session workbench front.

The suite drives the new runtime-view + controller + shell stack with a fake
page, fake runtime host/port and immediate or deferred thread dispatchers; no
display or desktop runtime is required.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import anyio
import flet as ft
import pytest
from coco.agent.front_kernel import action_hint
from coco.agent.loop import AgentLoop
from coco.api.assembly import PluginSource, ProjectRef
from coco.api.front import FrontEvent, FrontSnapshot, RuntimeRef
from coco.api.models import Event, EventKind, ImagePart, Message
from coco.api.resources import (
    CommandResult,
    IntentReply,
    ObjectMeta,
    Resource,
    ResourceDefinition,
    ResourceEvent,
    ResourceIntent,
)
from coco.core.resources.definitions import (
    builtin_definitions,
    load_plugin_resources,
)
from coco.flet import theme
from coco.flet.app import FletApp
from coco.flet.blocks import AgentBlock, NoticeBlock, ReasoningBlock, UserBlock
from coco.flet.config import GuiConfig
from coco.flet.controller import FrontController, LaunchOptions
from coco.flet.keys import GUI_DEFAULTS
from coco.flet.palette import palette_items
from coco.flet.projects import ProjectRegistry
from coco.flet.view import Dispatcher, FletRuntimeView
from coco.flet.workspace import Pane, SplitNode, Workspace
from coco.sessions import SessionStore
from coco.tools.builtin import CodingTools


@pytest.fixture(autouse=True)
def _isolated_state(coco_home):
    return coco_home


@pytest.fixture(autouse=True)
def _reset_ui_language():
    from coco.flet import i18n

    i18n.set_language("zh")
    yield
    i18n.set_language("zh")


_DEFINITIONS: tuple[ResourceDefinition, ...] | None = None


def _definitions() -> tuple[ResourceDefinition, ...]:
    """The active definition set the workbench projects in tests."""
    global _DEFINITIONS
    if _DEFINITIONS is None:
        loaded: list[ResourceDefinition] = []
        for key, cls in (
            ("agent-loop", AgentLoop),
            ("sessions", SessionStore),
            ("tools", CodingTools),
        ):
            loaded.extend(
                load_plugin_resources(
                    PluginSource(key=key, cls=cls, version="0.1.0")
                ).definitions
            )
        loaded.extend(builtin_definitions("0.1.0"))
        _DEFINITIONS = tuple(loaded)
    return _DEFINITIONS


def _definition(kind: str) -> ResourceDefinition:
    return next(item for item in _definitions() if item.kind == kind)


def _resource(
    kind: str,
    name: str,
    *,
    spec: dict[str, Any] | None = None,
    status: dict[str, Any] | None = None,
    namespace: str = "",
    version: int = 1,
) -> Resource:
    definition = _definition(kind)
    return Resource(
        kind=definition.type,
        metadata=ObjectMeta(
            namespace=namespace,
            name=name,
            resource_version=version,
            generation=1,
            uid=f"{namespace}-{name}",
        ),
        spec=dict(spec or {}),
        status=dict(status or {}),
    )


def _session_resource(
    session_id: str,
    *,
    title: str = "chat",
    model: str = "local/fast",
    namespace: str = "runtime-1",
    version: int = 1,
) -> Resource:
    return _resource(
        "Session",
        session_id,
        namespace=namespace,
        version=version,
        spec={"title": title},
        status={
            "title": title,
            "updated": None,
            "turns": 0,
            "project": {"key": "", "root": "", "name": ""},
            "cwd": "",
            "model": model,
            "compacting": False,
        },
    )


def _model_resource(
    selection: str = "local/fast",
    *,
    label: str = "local / fast (echo-1)",
    namespace: str = "runtime-1",
    version: int = 1,
) -> Resource:
    provider, _, name = selection.partition("/")
    return _resource(
        "Model",
        selection,
        namespace=namespace,
        version=version,
        spec={
            "provider": provider,
            "name": name,
            "wire_id": "echo-1",
            "label": label,
            "type": "echo",
            "params": {},
            "meta": {},
        },
    )


def _profile_resource(
    name: str = "agent",
    *,
    current: bool = True,
    namespace: str = "runtime-1",
    version: int = 1,
) -> Resource:
    return _resource(
        "Profile",
        name,
        namespace=namespace,
        version=version,
        spec={"name": name, "summary": "agent plugins"},
        status={"current": current},
    )


class FakeWindow:
    def __init__(self) -> None:
        self.width = 0
        self.height = 0
        self.min_width = 0
        self.min_height = 0
        self.prevent_close = False
        self.title_bar_hidden = False
        self.frameless = False
        self.on_event = None
        self.destroyed = False

    async def destroy(self) -> None:
        self.destroyed = True


class FakePage:
    def __init__(self, *, width: int = 1440, height: int = 900) -> None:
        self.width = width
        self.height = height
        self.controls: list[Any] = []
        self.updates = 0
        self.dialogs: list[Any] = []
        self.tasks: list[Any] = []
        self.window = FakeWindow()
        self.theme = None
        self.dark_theme = None
        self.theme_mode = None
        self.platform_brightness: Any = None
        self.on_keyboard_event = None
        self.title = ""
        self.bgcolor = None
        self.padding = None
        self.spacing = None

    def add(self, *controls: Any) -> None:
        self.controls.extend(controls)

    def update(self) -> None:
        self.updates += 1

    def show_dialog(self, dialog: Any) -> None:
        self.dialogs.append(dialog)

    def pop_dialog(self) -> None:
        if self.dialogs:
            self.dialogs.pop()

    def run_task(self, fn: Any) -> Any:
        self.tasks.append(fn)
        return None


class ImmediateLoop:
    def __init__(self) -> None:
        self.closed = False

    def is_closed(self) -> bool:
        return self.closed

    def call_soon_threadsafe(self, fn: Any, *args: Any) -> None:
        fn(*args)


class DeferredLoop:
    def __init__(self) -> None:
        self.callbacks: list[tuple[Any, tuple[Any, ...]]] = []

    def is_closed(self) -> bool:
        return False

    def call_soon_threadsafe(self, fn: Any, *args: Any) -> None:
        self.callbacks.append((fn, args))

    def run_all(self) -> int:
        callbacks, self.callbacks = self.callbacks, []
        for fn, args in callbacks:
            fn(*args)
        return len(callbacks)


class FakePort:
    def __init__(
        self,
        ref: RuntimeRef,
        *,
        definitions: tuple[ResourceDefinition, ...] = (),
        resources: tuple[Resource, ...] = (),
        on_intent: Any = None,
    ) -> None:
        self.ref = ref
        self.state = "starting"
        self.snapshot: FrontSnapshot | None = None
        self._view: Any = None
        self._initial_snapshot: FrontSnapshot | None = None
        self._subscribers: list[Any] = []
        self.sent: list[str] = []
        self.panels: list[Any] = []
        self.stopped: list[str] = []
        self.cancel_count = 0
        self.closed = False
        self.started = False
        self._definitions = tuple(definitions)
        self._resources: dict[tuple[str, str, str], Resource] = {
            (item.kind, item.metadata.namespace, item.metadata.name): item
            for item in resources
        }
        self._resource_version = max(
            (item.metadata.resource_version for item in resources), default=0
        )
        self.intents: list[ResourceIntent] = []
        self.on_intent = on_intent

    async def start(self) -> FrontSnapshot:
        self.started = True
        self.state = "idle"
        self.snapshot = self._initial_snapshot
        if self._view is not None and self.snapshot is not None:
            self._view.configure(self.snapshot)
        return self.snapshot  # type: ignore[return-value]

    async def send(self, line: str) -> None:
        self.sent.append(line)

    def cancel(self) -> None:
        self.cancel_count += 1

    async def answer(self, request_id: str, decision: str) -> None:
        del request_id, decision

    async def stop_task(self, task_id: str) -> None:
        self.stopped.append(task_id)

    async def close(self) -> None:
        self.closed = True
        self.state = "stopped"

    def subscribe(self, handler: Any) -> Any:
        self._subscribers.append(handler)

        def unsubscribe() -> None:
            if handler in self._subscribers:
                self._subscribers.remove(handler)

        return unsubscribe

    @property
    def resources(self) -> Any:
        return self

    def definitions(self) -> tuple[ResourceDefinition, ...]:
        return self._definitions

    def list_resources(
        self, kind: str | None = None, namespace: str = "", since: int | None = None
    ) -> tuple[tuple[Resource, ...], int]:
        rows = [
            resource
            for resource in self._resources.values()
            if (kind is None or resource.kind == kind)
            and (not namespace or resource.metadata.namespace == namespace)
            and (
                since is None
                or resource.metadata.resource_version > since
            )
        ]
        rows.sort(key=lambda item: (item.kind, item.metadata.namespace, item.metadata.name))
        return tuple(rows), self._resource_version

    async def apply_resource_intent(self, intent: ResourceIntent) -> IntentReply:
        self.intents.append(intent)
        if self.on_intent is not None:
            return self.on_intent(intent)
        return IntentReply(request_id=intent.request_id, ok=True)

    def emit(
        self,
        event: Event,
        *,
        session: str | None = None,
        resource: ResourceEvent | None = None,
    ) -> None:
        update = FrontEvent(
            runtime=self.ref.runtime,
            event=event,
            session=session,
            resource=resource,
        )
        for handler in list(self._subscribers):
            handler(update)

    def push_resource(self, op: Any, resource: Resource) -> ResourceEvent:
        key = (resource.kind, resource.metadata.namespace, resource.metadata.name)
        if op == "deleted":
            self._resources.pop(key, None)
        else:
            self._resources[key] = resource
        self._resource_version = max(
            self._resource_version, resource.metadata.resource_version
        )
        event = ResourceEvent(
            op=op, resource=resource, resource_version=resource.metadata.resource_version
        )
        self.emit(
            Event(kind=f"resource.{op}", detail={"kind": resource.kind}),
            resource=event,
        )
        return event


class FakeHost:
    def __init__(
        self,
        mode: str,
        view_factory: Any,
        *,
        labels: dict[str, str] | None = None,
        selection: str | None = None,
        commands: tuple[tuple[str, str], ...] = (),
        tasks: tuple[Any, ...] = (),
        notice: str | None = None,
        error: str | None = None,
        status_left: tuple[str, ...] = ("model", "review"),
        status_right: tuple[str, ...] = ("ctx", "tok", "state"),
        definitions: tuple[ResourceDefinition, ...] | None = None,
        resources: tuple[Resource, ...] = (),
        on_intent: Any = None,
    ) -> None:
        self.mode = mode
        self._view_factory = view_factory
        self.labels = dict(labels or {})
        self.selection = selection
        self.commands = tuple(commands)
        self.tasks = tuple(tasks)
        self.notice = notice
        self.error = error
        self.status_left = tuple(status_left)
        self.status_right = tuple(status_right)
        self.definitions = tuple(definitions) if definitions is not None else _definitions()
        self.resources = tuple(resources)
        self.on_intent = on_intent
        self.ports: list[FakePort] = []
        self.requests: list[tuple[Any, bool, str | None]] = []
        self.model_overrides: list[str | None] = []
        self.ephemeral_flags: list[bool] = []
        self.closed = False

    async def create(
        self,
        request: Any,
        *,
        new: bool = False,
        resume: str | None = None,
        resume_latest: bool = False,
        model: str | None = None,
        ephemeral: bool = False,
    ) -> FakePort:
        runtime_id = request.runtime_id or f"runtime-{len(self.ports) + 1}"
        self.model_overrides.append(model)
        self.ephemeral_flags.append(ephemeral)
        ref = RuntimeRef(
            runtime=runtime_id,
            project=request.project,
            profile=request.profile or "agent",
            session=resume,
        )
        port = FakePort(
            ref,
            definitions=self.definitions,
            resources=self.resources,
            on_intent=self.on_intent,
        )
        port._view = self._view_factory(ref, port)
        port._initial_snapshot = FrontSnapshot(
            ref=ref,
            notice=self.notice,
            error=self.error,
            tasks=self.tasks,
            definitions=self.definitions,
        )
        self.ports.append(port)
        self.requests.append((request, new, resume))
        return port

    def list(self) -> tuple[RuntimeRef, ...]:
        return tuple(port.ref for port in self.ports)

    async def close(self) -> None:
        self.closed = True
        for port in self.ports:
            await port.close()


async def build_app(
    root: Any,
    *,
    config: GuiConfig | None = None,
    launch_mode: str = "local",
    launch: dict[str, Any] | None = None,
    width: int = 1440,
    height: int = 900,
    chords: dict[str, tuple[str, ...]] | None = None,
    **snapshot: Any,
) -> tuple[FletApp, FakePage, FrontController, FakeHost, list[str]]:
    settings = config or GuiConfig(theme="dark", lsp=False)
    registry = ProjectRegistry.load(initial_root=root, profile="agent")
    options = LaunchOptions(
        project=registry.first().to_ref(profile="agent"),
        profile="agent",
        runtime=launch_mode,
        **(launch or {}),
    )
    modes: list[str] = []

    def factory(mode: str, view_factory: Any) -> FakeHost:
        modes.append(mode)
        return FakeHost(mode, view_factory, **snapshot)

    controller = FrontController(
        config=settings,
        registry=registry,
        launch=options,
        chords=chords,
        host_factory=factory,
        dispatcher=Dispatcher(),
    )
    controller.bind_loop(ImmediateLoop())
    page = FakePage(width=width, height=height)
    app = FletApp(page, controller, config=settings)
    await app.mount()
    await app.boot()
    app._tick()
    assert isinstance(controller.host, FakeHost)
    return app, page, controller, controller.host, modes


def walk_texts(root: Any) -> list[str]:
    """Collect string values from a Flet control tree."""
    out: list[str] = []
    seen: set[int] = set()
    stack: list[Any] = [root]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            out.append(item)
            continue
        if item is None or id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, (list, tuple)):
            stack.extend(item)
            continue
        value = getattr(item, "value", None)
        if isinstance(value, str):
            out.append(value)
        content = getattr(item, "content", None)
        if isinstance(content, str):
            out.append(content)
        elif content is not None:
            stack.append(content)
        controls = getattr(item, "controls", None)
        if controls:
            stack.extend(controls)
        title = getattr(item, "title", None)
        if isinstance(title, str):
            out.append(title)
        elif title is not None:
            stack.append(title)
    return out


def walk_controls(root: Any) -> list[Any]:
    """Collect Flet controls reachable through content/controls links."""
    out: list[Any] = []
    seen: set[int] = set()
    stack: list[Any] = [root]
    while stack:
        item = stack.pop()
        if item is None or isinstance(item, str) or id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, (list, tuple)):
            stack.extend(item)
            continue
        out.append(item)
        content = getattr(item, "content", None)
        if content is not None and not isinstance(content, str):
            stack.append(content)
        controls = getattr(item, "controls", None)
        if isinstance(controls, (list, tuple)):
            stack.extend(controls)
    return out


def found_pane(workspace: Any, kind: str, ref: str) -> Any:
    found = workspace.find(kind, ref)
    assert found is not None
    return found[0]


def found_tab(workspace: Any, kind: str, ref: str) -> Any:
    found = workspace.find(kind, ref)
    assert found is not None
    return found[1]


def key(key: str, *, ctrl: bool = False, alt: bool = False, shift: bool = False) -> Any:
    return SimpleNamespace(key=key, ctrl=ctrl, alt=alt, shift=shift)


# -- mount, shell, breakpoints ------------------------------------------------


@pytest.mark.anyio
async def test_mount_opens_session_workbench_with_sidebar_and_no_titlebar(tmp_path):
    app, page, controller, _host, modes = await build_app(tmp_path)
    assert modes == ["local"]
    assert page.title == "coco"
    assert page.window.width == 1280 and page.window.height == 820
    assert page.window.min_width == 960 and page.window.min_height == 640
    assert page.window.prevent_close is True
    assert page.window.title_bar_hidden is True
    assert page.window.frameless is True
    assert page.on_keyboard_event is not None
    assert page.theme_mode is not None and page.theme_mode.name == "DARK"
    assert page.controls
    assert controller.runtime_order == ["runtime-1"]
    assert controller.active_runtime == "runtime-1"
    assert controller.active_conversation() == "runtime-1"
    assert controller.inbox_open is False
    assert app.tokens.bg_base == theme.DARK.bg_base
    # Sidebar is the project/session tree; there is no cockpit view.
    assert app._sidebar_container.visible is True
    assert app._sidebar_container.width == 248
    sidebar_texts = walk_texts(app._sidebar_container.content)
    assert not any("收件箱" in text for text in sidebar_texts)
    assert any("项目" in text for text in sidebar_texts)
    assert any("添加项目" in text for text in sidebar_texts)
    assert any(tmp_path.name in text for text in sidebar_texts)
    assert not any("驾驶舱" in text for text in sidebar_texts)
    assert not any("归档" in text for text in sidebar_texts)
    assert app._tabs_box.visible is True
    assert app._context_container.visible is True
    assert app._context_container.width == 340
    texts = walk_texts(app.root)
    assert any("收件箱" in text for text in texts)
    assert not any("驾驶舱" in text for text in texts)
    assert "Ctrl+K command" in app._status_text.value
    assert app.boot_error is None


@pytest.mark.anyio
async def test_workbench_display_and_composer_fill_available_width(tmp_path):
    app, _page, controller, _host, _modes = await build_app(tmp_path)
    rid = controller.runtime_order[0]
    controller.open_workbench(rid)
    view = controller.views[rid]
    view.show_user("hello")
    app._tick()
    workbench = app._workbench(rid)
    assert workbench._dock_column.width is None
    block = view.state.blocks[-1].control
    assert block.controls[0].expand is True
    assert block.controls[0].width is None

    app._on_keyboard(key("b", ctrl=True))
    app._tick()
    assert app._sidebar_container.visible is False
    assert workbench._dock_column.width is None
    assert view.state.blocks[-1].control.controls[0].expand is True


@pytest.mark.anyio
async def test_sidebar_file_tree_opens_edits_diffs_and_saves_files(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    source_dir = root / "src"
    source_dir.mkdir()
    source = source_dir / "app.py"
    source.write_text("print('hi')\n", encoding="utf-8")
    app, _page, controller, _host, _modes = await build_app(root)
    app._tick()
    app._set_sidebar_mode("files")
    app._tick()
    texts = walk_texts(app._sidebar_container.content)
    assert any("会话" in text for text in texts)
    assert any("文件" in text for text in texts)
    assert any("proj" in text for text in texts)
    assert any("src" in text for text in texts)
    assert any("app.py" in text for text in texts)

    app._toggle_dir(str(source_dir.resolve()))
    app._tick()
    assert not any("app.py" in text for text in walk_texts(app._sidebar_container.content))
    app._toggle_dir(str(source_dir.resolve()))
    app._tick()
    assert any("app.py" in text for text in walk_texts(app._sidebar_container.content))

    resolved = str(source.resolve())
    app._open_file(resolved)
    app._tick()
    assert controller.active_file == resolved
    assert controller.open_files == [resolved]
    tabs_texts = walk_texts(app._code_tabs_box.content)
    assert any("app.py" in text for text in tabs_texts)
    editor = app._editor_view(resolved)
    # The file opens as a code-pane tab; the chat stays mounted beside it.
    assert app._code_body.content is editor.control
    assert app._center_body.content is not editor.control
    runtime = controller.active_runtime
    assert runtime is not None
    assert app._center_body.content is app._workbench(runtime).control
    workspace = controller.workspace
    assert isinstance(workspace.root, SplitNode)
    session_pane = workspace.session_pane()
    code_pane = workspace.code_pane()
    assert session_pane is not None and code_pane is not None
    assert app._pane_controls[session_pane.id] is not None
    assert app._pane_controls[code_pane.id] is app._code_pane_container
    assert editor._editor.value == "print('hi')\n"
    assert editor.buffer.dirty is False

    editor._editor.value = "print('hello')\n"
    editor._changed()
    app._tick()
    assert editor.buffer.dirty is True
    assert any("已修改" in text for text in walk_texts(editor._header_box))
    assert any(path == resolved for path in app._dirty_file_paths())

    editor._toggle_diff()
    app._tick()
    assert editor._diff_box.visible is True
    assert any("print('hello')" in text for text in walk_texts(editor._diff_box.content))

    editor._save()
    app._tick()
    assert source.read_text(encoding="utf-8") == "print('hello')\n"
    assert editor.buffer.dirty is False

    editor._editor.value = "oops"
    editor._changed()
    editor._revert()
    app._tick()
    assert editor._editor.value == "print('hello')\n"
    assert editor.buffer.dirty is False

    # Opening a session tab focuses the session pane while the code pane stays open.
    controller.open_workbench(controller.runtime_order[0])
    app._tick()
    assert controller.active_file == resolved
    focused = controller.workspace.focused_pane()
    assert focused is not None and focused.kind == "session"
    assert app._center_body.content is app._workbench(controller.runtime_order[0]).control
    assert app._code_body.content is editor.control

    # Binary and out-of-project files show an error instead of editing.
    blob = root / "blob.bin"
    blob.write_bytes(b"\x00\x01\x02")
    app._open_file(str(blob.resolve()))
    app._tick()
    assert app._editor_view(str(blob.resolve())).buffer.error is not None
    outside = tmp_path / "outside.txt"
    outside.write_text("x", encoding="utf-8")
    app._open_file(str(outside.resolve()))
    app._tick()
    assert "不在已注册项目目录内" in (app._editor_view(str(outside.resolve())).buffer.error or "")

    controller.close_file(str(outside.resolve()))
    controller.close_file(str(blob.resolve()))
    controller.close_file(resolved)
    app._tick()
    assert controller.open_files == []
    assert controller.active_file is None
    assert controller.workspace.code_pane() is None
    assert app._code_pane_container.visible is False


_FAKE_LSP_SERVER_SOURCE = '''\
import json, os, sys

log_path, counter_path = sys.argv[1], sys.argv[2]
crash_on = {int(part) for part in sys.argv[3].split(",") if part} if len(sys.argv) > 3 else set()
with open(counter_path, "a", encoding="utf-8") as counter:
    counter.write("x\\n")
with open(counter_path, encoding="utf-8") as counter:
    start = len(counter.read().splitlines())

def log(entry):
    entry["start"] = start
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\\n")

log({"event": "start", "pid": os.getpid()})

def read():
    headers = {}
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        if line in (b"\\r\\n", b"\\n"):
            break
        key, value = line.decode().split(":", 1)
        headers[key.strip().lower()] = value.strip()
    body = sys.stdin.buffer.read(int(headers["content-length"]))
    return json.loads(body)

def send(message):
    body = json.dumps(message).encode("utf-8")
    sys.stdout.buffer.write(f"Content-Length: {len(body)}\\r\\n\\r\\n".encode() + body)
    sys.stdout.buffer.flush()

def diagnose(uri, text):
    send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics",
          "params": {"uri": uri, "diagnostics": [{
              "range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 1}},
              "severity": 1, "message": text, "source": "fake"}]}})

while True:
    message = read()
    if message is None:
        break
    log({"message": message})
    method = message.get("method")
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": message["id"], "result": {"capabilities": {}}})
        if start in crash_on:
            break
    elif method == "textDocument/didOpen":
        document = message["params"]["textDocument"]
        diagnose(document["uri"], document["text"])
    elif method == "textDocument/didChange":
        params = message["params"]
        diagnose(params["textDocument"]["uri"], params["contentChanges"][-1]["text"])
    elif method == "shutdown":
        send({"jsonrpc": "2.0", "id": message["id"], "result": None})
    elif method == "exit":
        break
'''


def write_fake_lsp_server(path: Path) -> Path:
    path.write_text(_FAKE_LSP_SERVER_SOURCE, encoding="utf-8")
    return path


def fake_lsp_command(server: Path, log: Path, counter: Path, crash_on: str = "") -> tuple[str, ...]:
    import sys

    return (sys.executable, str(server), str(log), str(counter), crash_on)


def lsp_messages(
    log: Path, *, start: int | None = None, method: str | None = None
) -> list[dict[str, Any]]:
    if not log.exists():
        return []
    messages: list[dict[str, Any]] = []
    for line in log.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if start is not None and entry.get("start") != start:
            continue
        message = entry.get("message")
        if not isinstance(message, dict):
            continue
        if method is not None and message.get("method") != method:
            continue
        messages.append(message)
    return messages


def lsp_server_starts(log: Path) -> list[int]:
    if not log.exists():
        return []
    starts: list[int] = []
    for line in log.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if entry.get("event") == "start":
            starts.append(int(entry["start"]))
    return starts


def lsp_did_open_text(
    log: Path, path: str, *, start: int | None = None
) -> str | None:
    uri = Path(path).resolve().as_uri()
    for message in lsp_messages(log, start=start, method="textDocument/didOpen"):
        document = message.get("params", {}).get("textDocument", {})
        if document.get("uri") == uri:
            return cast(str | None, document.get("text"))
    return None


def lsp_did_open_paths(log: Path, *, start: int | None = None) -> set[str]:
    from coco.flet.lsp import _uri_to_path

    return {
        _uri_to_path(
            str(message.get("params", {}).get("textDocument", {}).get("uri", ""))
        )
        for message in lsp_messages(log, start=start, method="textDocument/didOpen")
    }


def lsp_did_change_texts(
    log: Path, path: str, *, start: int | None = None
) -> list[str]:
    uri = Path(path).resolve().as_uri()
    texts: list[str] = []
    for message in lsp_messages(log, start=start, method="textDocument/didChange"):
        params = message.get("params", {})
        if params.get("textDocument", {}).get("uri") == uri:
            texts.append(str(params.get("contentChanges", [{}])[-1].get("text", "")))
    return texts


def lsp_did_close_paths(log: Path, *, start: int | None = None) -> set[str]:
    from coco.flet.lsp import _uri_to_path

    return {
        _uri_to_path(
            str(message.get("params", {}).get("textDocument", {}).get("uri", ""))
        )
        for message in lsp_messages(log, start=start, method="textDocument/didClose")
    }


def wait_for(check: Any, message: str, *, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if check():
            return
        time.sleep(0.02)
    raise AssertionError(message)


def test_lsp_client_close_releases_stdio_pipes(tmp_path: Path):
    from coco.flet.lsp import LspClient, LspServerSpec

    server = write_fake_lsp_server(tmp_path / "fake_lsp.py")
    log = tmp_path / "lsp.log"
    counter = tmp_path / "lsp-starts.txt"
    root = tmp_path / "proj"
    root.mkdir()
    spec = LspServerSpec(
        "fake-lsp", fake_lsp_command(server, log, counter), "python"
    )
    client = LspClient(root, spec, on_diagnostics=lambda _path, _diagnostics: None)
    client.start()
    assert client._initialized.wait(5.0), "fake language server did not initialize"
    process = client._process
    reader = client._reader
    assert process is not None and process.stdin is not None and process.stdout is not None
    assert reader is not None
    client.close()
    assert process.poll() is not None
    assert process.stdin.closed is True
    assert process.stdout.closed is True
    reader.join(2.0)
    assert reader.is_alive() is False


def test_lsp_manager_replaces_server_that_exits_after_initialize(tmp_path: Path):
    from coco.flet.lsp import LspManager, LspServerSpec

    server = write_fake_lsp_server(tmp_path / "fake_lsp.py")
    log = tmp_path / "lsp.log"
    counter = tmp_path / "lsp-starts.txt"
    root = tmp_path / "proj"
    root.mkdir()
    first = root / "a.py"
    second = root / "b.py"
    first.write_text("a = 1\n", encoding="utf-8")
    second.write_text("b = 1\n", encoding="utf-8")
    spec = LspServerSpec(
        "fake-lsp", fake_lsp_command(server, log, counter, "1"), "python"
    )
    manager = LspManager(
        resolver=lambda path: spec if path.suffix == ".py" else None, debounce=0
    )
    first_path, second_path = str(first.resolve()), str(second.resolve())
    try:
        manager.open_document(first_path, "a = 1\n", root)
        first_client = manager._clients[(str(root.resolve()), "fake-lsp")]
        wait_for(lambda: not first_client.alive, "first language server did not exit")
        assert manager.status(first_path) == ""
        assert manager.diagnostics(first_path) == ()
        manager.open_document(second_path, "b = 1\n", root)
        wait_for(
            lambda: lsp_did_open_paths(log, start=2) == {first_path, second_path},
            "replacement server did not reopen both documents",
        )
        assert lsp_server_starts(log) == [1, 2]
        assert lsp_did_open_text(log, first_path, start=2) == "a = 1\n"
        assert lsp_did_open_text(log, second_path, start=2) == "b = 1\n"
        assert manager.status(first_path) == "LSP fake-lsp"
        assert manager.status(second_path) == "LSP fake-lsp"
        assert first_client._process is not None
        assert first_client._process.stdin is not None
        assert first_client._process.stdin.closed is True
    finally:
        manager.close()


def test_lsp_manager_restarts_crashed_server_and_reopens_open_documents(tmp_path: Path):
    from coco.flet.lsp import LspManager, LspServerSpec

    server = write_fake_lsp_server(tmp_path / "fake_lsp.py")
    log = tmp_path / "lsp.log"
    counter = tmp_path / "lsp-starts.txt"
    root = tmp_path / "proj"
    root.mkdir()
    first = root / "a.py"
    second = root / "b.py"
    first.write_text("a = 1\n", encoding="utf-8")
    second.write_text("b = 1\n", encoding="utf-8")
    spec = LspServerSpec("fake-lsp", fake_lsp_command(server, log, counter), "python")
    manager = LspManager(
        resolver=lambda path: spec if path.suffix == ".py" else None, debounce=1.0
    )
    first_path, second_path = str(first.resolve()), str(second.resolve())
    try:
        manager.open_document(first_path, "a = 1\n", root)
        manager.open_document(second_path, "b = 1\n", root)
        wait_for(
            lambda: lsp_did_open_paths(log, start=1) == {first_path, second_path},
            "first server did not receive both didOpen notifications",
        )
        assert manager.status(first_path) == "LSP fake-lsp"
        manager.change_document(first_path, "a = pending\n")
        assert manager._pending_text[first_path] == "a = pending\n"
        crashed = manager._clients[(str(root.resolve()), "fake-lsp")]
        assert crashed._process is not None
        crashed._process.kill()
        crashed._process.wait(timeout=5.0)
        assert not crashed.alive
        assert manager.status(first_path) == ""
        assert manager.diagnostics(first_path) == ()
        manager.open_document(second_path, "b = reopened\n", root)
        wait_for(
            lambda: lsp_did_open_paths(log, start=2) == {first_path, second_path},
            "replacement server did not reopen both documents",
        )
        assert lsp_server_starts(log) == [1, 2]
        assert lsp_did_open_text(log, first_path, start=2) == "a = pending\n"
        assert lsp_did_open_text(log, second_path, start=2) == "b = reopened\n"
        assert manager.status(first_path) == "LSP fake-lsp"
        assert manager.status(second_path) == "LSP fake-lsp"
        wait_for(
            lambda: bool(manager.diagnostics(first_path))
            and manager.diagnostics(first_path)[0].message == "a = pending\n",
            "replacement diagnostics did not arrive",
        )
        assert crashed not in manager._clients.values()
        assert crashed._process.stdin is not None
        assert crashed._process.stdin.closed is True
    finally:
        manager.close()


def test_lsp_manager_edit_after_crash_recovers(tmp_path: Path):
    from coco.flet.lsp import LspManager, LspServerSpec

    server = write_fake_lsp_server(tmp_path / "fake_lsp.py")
    log = tmp_path / "lsp.log"
    counter = tmp_path / "lsp-starts.txt"
    root = tmp_path / "proj"
    root.mkdir()
    source = root / "a.py"
    source.write_text("a = 1\n", encoding="utf-8")
    spec = LspServerSpec("fake-lsp", fake_lsp_command(server, log, counter), "python")
    manager = LspManager(
        resolver=lambda path: spec if path.suffix == ".py" else None, debounce=0
    )
    path = str(source.resolve())
    try:
        manager.open_document(path, "a = 1\n", root)
        wait_for(
            lambda: lsp_did_open_text(log, path, start=1) == "a = 1\n",
            "first server did not receive didOpen",
        )
        crashed = manager._clients[(str(root.resolve()), "fake-lsp")]
        assert crashed._process is not None
        crashed._process.kill()
        crashed._process.wait(timeout=5.0)
        manager.change_document(path, "a = edited\n")
        wait_for(
            lambda: lsp_did_open_text(log, path, start=2) == "a = edited\n",
            "replacement server did not reopen the document with the edited text",
        )
        assert lsp_server_starts(log) == [1, 2]
        assert manager.status(path) == "LSP fake-lsp"
        manager.change_document(path, "a = again\n")
        wait_for(
            lambda: "a = again\n" in lsp_did_change_texts(log, path, start=2),
            "live edit did not reach the replacement server",
        )
        assert len(lsp_messages(log, start=2, method="textDocument/didOpen")) == 1
    finally:
        manager.close()


def test_lsp_manager_debounced_flush_restarts_crashed_server(tmp_path: Path):
    from coco.flet.lsp import LspManager, LspServerSpec

    server = write_fake_lsp_server(tmp_path / "fake_lsp.py")
    log = tmp_path / "lsp.log"
    counter = tmp_path / "lsp-starts.txt"
    root = tmp_path / "proj"
    root.mkdir()
    source = root / "a.py"
    source.write_text("a = 1\n", encoding="utf-8")
    spec = LspServerSpec("fake-lsp", fake_lsp_command(server, log, counter), "python")
    manager = LspManager(
        resolver=lambda path: spec if path.suffix == ".py" else None, debounce=0.4
    )
    path = str(source.resolve())
    try:
        manager.open_document(path, "a = 1\n", root)
        wait_for(
            lambda: lsp_did_open_text(log, path, start=1) == "a = 1\n",
            "first server did not receive didOpen",
        )
        crashed = manager._clients[(str(root.resolve()), "fake-lsp")]
        assert crashed._process is not None
        manager.change_document(path, "a = pending\n")
        crashed._process.kill()
        crashed._process.wait(timeout=5.0)
        wait_for(
            lambda: lsp_did_open_text(log, path, start=2) == "a = pending\n",
            "debounced flush did not restart the server with pending text",
        )
        assert lsp_server_starts(log) == [1, 2]
        assert manager.status(path) == "LSP fake-lsp"
    finally:
        manager.close()


@pytest.mark.anyio
async def test_flet_close_paths_send_did_close_and_forget_documents(tmp_path, monkeypatch):
    from coco.flet.lsp import LspManager, LspServerSpec

    root = tmp_path / "proj"
    root.mkdir()
    first = root / "first.py"
    second = root / "second.py"
    first.write_text("one = 1\n", encoding="utf-8")
    second.write_text("two = 2\n", encoding="utf-8")
    first_path, second_path = str(first.resolve()), str(second.resolve())
    server = write_fake_lsp_server(tmp_path / "fake_lsp.py")
    log = tmp_path / "lsp.log"
    counter = tmp_path / "lsp-starts.txt"
    spec = LspServerSpec("fake-lsp", fake_lsp_command(server, log, counter), "python")
    manager = LspManager(
        resolver=lambda path: spec if path.suffix == ".py" else None, debounce=0
    )

    def factory(*, on_diagnostics: Any = None, **_kwargs: Any) -> LspManager:
        manager._on_diagnostics = on_diagnostics
        return manager

    monkeypatch.setattr("coco.flet.app.LspManager", factory)
    app, _page, controller, _host, _modes = await build_app(
        root, config=GuiConfig(theme="dark", lsp=True)
    )
    try:
        app._tick()
        app._open_file(first_path)
        app._open_file(second_path)
        app._tick()
        wait_for(
            lambda: lsp_did_open_paths(log, start=1) == {first_path, second_path},
            "language server did not receive both didOpen notifications",
        )
        found = controller.workspace.find("file", first_path)
        assert found is not None
        pane, tab = found
        app._close_pane_tab(pane.id, tab.id)
        app._tick()
        assert first_path not in manager._doc_clients
        assert first_path not in controller.open_files
        wait_for(
            lambda: first_path in lsp_did_close_paths(log, start=1),
            "pane tab close did not send didClose",
        )
        editor = app._editor_view(second_path)
        editor.sync()
        close_button = next(
            control
            for control in walk_controls(editor._header_box)
            if getattr(control, "tooltip", None) == "关闭文件"
        )
        assert close_button.on_click is not None
        close_button.on_click(None)
        app._tick()
        assert second_path not in manager._doc_clients
        assert second_path not in controller.open_files
        wait_for(
            lambda: second_path in lsp_did_close_paths(log, start=1),
            "editor close button did not send didClose",
        )
        assert lsp_did_close_paths(log, start=1) == {first_path, second_path}
    finally:
        manager.close()


@pytest.mark.anyio
async def test_lsp_client_publishes_diagnostics_and_editor_renders_them(tmp_path):
    import sys
    from coco.flet.editor import EditorView, load_buffer
    from coco.flet.lsp import LspDiagnostic, LspManager, LspServerSpec

    server = tmp_path / "fake_lsp.py"
    server.write_text(
        "import json, sys\n"
        "def read():\n"
        "    headers = {}\n"
        "    while True:\n"
        "        line = sys.stdin.buffer.readline()\n"
        "        if not line: return None\n"
        "        if line in (b'\\r\\n', b'\\n'): break\n"
        "        k, v = line.decode().split(':', 1)\n"
        "        headers[k.strip().lower()] = v.strip()\n"
        "    body = sys.stdin.buffer.read(int(headers['content-length']))\n"
        "    return json.loads(body)\n"
        "def send(msg):\n"
        "    body = json.dumps(msg).encode()\n"
        "    sys.stdout.buffer.write(f'Content-Length: {len(body)}\\r\\n\\r\\n'.encode() + body)\n"
        "    sys.stdout.buffer.flush()\n"
        "while True:\n"
        "    msg = read()\n"
        "    if msg is None: break\n"
        "    method = msg.get('method')\n"
        "    if method == 'initialize':\n"
        "        send({'jsonrpc': '2.0', 'id': msg['id'], 'result': {'capabilities': {}}})\n"
        "    elif method == 'textDocument/didOpen':\n"
        "        uri = msg['params']['textDocument']['uri']\n"
        "        send({'jsonrpc': '2.0', 'method': 'textDocument/publishDiagnostics',\n"
        "              'params': {'uri': uri, 'diagnostics': [{\n"
        "                  'range': {'start': {'line': 1, 'character': 2}, 'end': {'line': 1, 'character': 5}},\n"
        "                  'severity': 1, 'message': 'fake error', 'source': 'fake'}]}})\n"
        "    elif method == 'shutdown':\n"
        "        send({'jsonrpc': '2.0', 'id': msg['id'], 'result': None})\n"
        "    elif method == 'exit': break\n",
        encoding="utf-8",
    )
    got: list[tuple[str, tuple[Any, ...]]] = []
    arrived = threading.Event()

    def on_diag(path: str, diagnostics: tuple[Any, ...]) -> None:
        got.append((path, diagnostics))
        arrived.set()

    spec = LspServerSpec("fake-lsp", (sys.executable, str(server)), "python")
    manager = LspManager(
        on_diagnostics=on_diag,
        resolver=lambda path: spec if path.suffix == ".py" else None,
        debounce=0,
    )
    root = tmp_path / "proj"
    root.mkdir()
    source = root / "app.py"
    source.write_text("x = 1\n", encoding="utf-8")
    try:
        manager.open_document(str(source), source.read_text(encoding="utf-8"), root)
        assert arrived.wait(5.0), "fake language server did not publish diagnostics"
        resolved = str(source.resolve())
        assert got[-1][0] == resolved
        diagnostic = got[-1][1][0]
        assert isinstance(diagnostic, LspDiagnostic)
        assert diagnostic.message == "fake error"
        assert diagnostic.severity == 1
        assert diagnostic.line_label == "2:3"
        assert manager.status(resolved) == "LSP fake-lsp"
        assert manager.diagnostics(resolved)[0].message == "fake error"
    finally:
        manager.close()

    _app, _page, controller, _host, _modes = await build_app(root)
    buffer = load_buffer(controller, str(source.resolve()))
    editor = EditorView(
        str(source.resolve()),
        buffer,
        controller,
        diagnostics_provider=lambda _path: (
            LspDiagnostic(0, 0, 0, 1, 1, "boom", "fake"),
        ),
        lsp_status=lambda _path: "LSP fake-lsp",
    )
    editor.sync()
    assert editor._diagnostics_box.visible is True
    assert any("boom" in text for text in walk_texts(editor._diagnostics_box.content))
    assert any("LSP fake-lsp" in text for text in walk_texts(editor._header_box))
    from coco.flet.code_editor import IssueType

    assert editor._editor.issues
    assert editor._editor.issues[0].line == 0
    assert editor._editor.issues[0].message == "boom"
    assert editor._editor.issues[0].type == IssueType.ERROR


@pytest.mark.anyio
async def test_editor_edit_updates_lsp_document_and_gutter_issues(tmp_path):
    import sys
    from coco.flet.editor import EditorView, load_buffer
    from coco.flet.lsp import LspManager, LspServerSpec

    server = tmp_path / "fake_edit_lsp.py"
    server.write_text(
        "import json, sys\n"
        "def read():\n"
        "    headers = {}\n"
        "    while True:\n"
        "        line = sys.stdin.buffer.readline()\n"
        "        if not line: return None\n"
        "        if line in (b'\\r\\n', b'\\n'): break\n"
        "        k, v = line.decode().split(':', 1)\n"
        "        headers[k.strip().lower()] = v.strip()\n"
        "    body = sys.stdin.buffer.read(int(headers['content-length']))\n"
        "    return json.loads(body)\n"
        "def send(msg):\n"
        "    body = json.dumps(msg).encode()\n"
        "    sys.stdout.buffer.write(f'Content-Length: {len(body)}\\r\\n\\r\\n'.encode() + body)\n"
        "    sys.stdout.buffer.flush()\n"
        "def diagnose(uri, text):\n"
        "    diagnostics = [] if 'good' in text else [{\n"
        "        'range': {'start': {'line': 1, 'character': 0}, 'end': {'line': 1, 'character': 3}},\n"
        "        'severity': 1, 'message': 'bad identifier', 'source': 'fake'}]\n"
        "    send({'jsonrpc': '2.0', 'method': 'textDocument/publishDiagnostics',\n"
        "          'params': {'uri': uri, 'diagnostics': diagnostics}})\n"
        "while True:\n"
        "    msg = read()\n"
        "    if msg is None: break\n"
        "    method = msg.get('method')\n"
        "    if method == 'initialize':\n"
        "        send({'jsonrpc': '2.0', 'id': msg['id'], 'result': {'capabilities': {}}})\n"
        "    elif method == 'textDocument/didOpen':\n"
        "        doc = msg['params']['textDocument']\n"
        "        diagnose(doc['uri'], doc['text'])\n"
        "    elif method == 'textDocument/didChange':\n"
        "        params = msg['params']\n"
        "        diagnose(params['textDocument']['uri'], params['contentChanges'][-1]['text'])\n"
        "    elif method == 'shutdown':\n"
        "        send({'jsonrpc': '2.0', 'id': msg['id'], 'result': None})\n"
        "    elif method == 'exit': break\n",
        encoding="utf-8",
    )
    arrived = threading.Event()
    cleared = threading.Event()

    def on_diag(path: str, diagnostics: tuple[Any, ...]) -> None:
        if diagnostics:
            arrived.set()
        else:
            cleared.set()

    spec = LspServerSpec("fake-lsp", (sys.executable, str(server)), "python")
    manager = LspManager(
        on_diagnostics=on_diag,
        resolver=lambda path: spec if path.suffix == ".py" else None,
        debounce=0,
    )
    root = tmp_path / "proj"
    root.mkdir()
    source = root / "app.py"
    source.write_text("x = 1\nbad_value\n", encoding="utf-8")
    _app, _page, controller, _host, _modes = await build_app(root)
    buffer = load_buffer(controller, str(source.resolve()))
    editor = EditorView(
        str(source.resolve()),
        buffer,
        controller,
        on_change=lambda path, text: manager.change_document(path, text),
        diagnostics_provider=manager.diagnostics,
        lsp_status=manager.status,
    )
    try:
        manager.open_document(str(source.resolve()), buffer.content, root)
        assert arrived.wait(5.0), "open diagnostic was not published"
        editor.sync()
        assert any("LSP fake-lsp" in text for text in walk_texts(editor._header_box))
        from coco.flet.code_editor import CodeLanguage, IssueType

        assert editor._editor.language == CodeLanguage.PYTHON
        assert editor._editor.issues
        assert editor._editor.issues[0].line == 1
        assert editor._editor.issues[0].message == "bad identifier"
        assert editor._editor.issues[0].type == IssueType.ERROR
        assert editor._diagnostics_box.visible is True

        editor._editor.value = "x = 1\ngood_value\n"
        editor._changed()
        assert cleared.wait(5.0), "didChange diagnostic was not published"
        editor.sync()
        assert editor.buffer.dirty is True
        assert editor._editor.issues == []
        assert editor._diagnostics_box.visible is False
    finally:
        manager.close()


@pytest.mark.anyio
async def test_sidebar_file_management_creates_renames_deletes_and_remaps_tabs(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    app, _page, controller, _host, _modes = await build_app(root)
    app._tick()
    app._set_sidebar_mode("files")
    app._tick()

    app._open_file_prompt("new_file")
    assert app._dialog_kind == "file"
    assert app._file_prompt_field is not None
    app._file_prompt_field.value = "src/new.py"
    app._submit_file_prompt()
    app._tick()
    created = root / "src" / "new.py"
    assert created.is_file()
    created_path = str(created.resolve())
    assert controller.active_file == created_path
    assert controller.open_files == [created_path]

    app._open_file_prompt("new_folder")
    assert app._file_prompt_field is not None
    app._file_prompt_field.value = "docs"
    app._submit_file_prompt()
    app._tick()
    docs = root / "docs"
    assert docs.is_dir()

    app._open_file_prompt("new_file")
    assert app._file_prompt_field is not None
    app._file_prompt_field.value = "../escape.txt"
    app._submit_file_prompt()
    assert app._dialog_kind == "file"
    assert app._file_prompt_error is not None and app._file_prompt_error.visible
    app._dismiss_dialog()

    app._open_file_prompt("rename", created_path)
    assert app._file_prompt_field is not None
    app._file_prompt_field.value = "src/renamed.py"
    app._submit_file_prompt()
    app._tick()
    renamed = root / "src" / "renamed.py"
    renamed_path = str(renamed.resolve())
    assert renamed.is_file()
    assert not created.exists()
    assert controller.open_files == [renamed_path]
    assert controller.active_file == renamed_path
    assert renamed_path in app._buffers and created_path not in app._buffers
    assert app._editor_view(renamed_path).path == renamed_path

    app._open_delete_dialog(renamed_path)
    assert app._dialog_kind == "delete"
    app._confirm_delete()
    app._tick()
    assert not renamed.exists()
    assert controller.open_files == []
    assert controller.active_file is None

    app._open_delete_dialog(str(docs.resolve()))
    assert app._dialog_kind == "delete"
    app._confirm_delete()
    app._tick()
    assert not docs.exists()


def test_gui_cli_module_imports_without_flet():
    import subprocess
    import sys

    code = (
        "import sys\n"
        "sys.modules['flet'] = None\n"
        "import coco.flet.cli as cli\n"
        "assert callable(cli.register)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_gui_cli_detects_fcitx_and_fills_missing_input_env(monkeypatch):
    from coco.flet import cli

    for name in (
        "GTK_IM_MODULE",
        "QT_IM_MODULE",
        "XMODIFIERS",
        "SDL_IM_MODULE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "disabled:")
    monkeypatch.setattr(cli, "_session_bus_socket", lambda: Path("/run/user/1000/bus"))
    monkeypatch.setattr(cli, "_fcitx_available", lambda: True)
    assert cli.configure_input_method() is True
    assert os.environ["GTK_IM_MODULE"] == "fcitx"
    assert os.environ["QT_IM_MODULE"] == "fcitx"
    assert os.environ["XMODIFIERS"] == "@im=fcitx"
    assert os.environ["SDL_IM_MODULE"] == "fcitx"
    assert os.environ["DBUS_SESSION_BUS_ADDRESS"] == "unix:path=/run/user/1000/bus"

    # A real session bus address is preserved.
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/custom/bus")
    assert cli.configure_input_method() is False
    assert os.environ["DBUS_SESSION_BUS_ADDRESS"] == "unix:path=/custom/bus"

    # Explicit user input-method settings win over the default.
    monkeypatch.setenv("GTK_IM_MODULE", "ibus")
    for name in ("QT_IM_MODULE", "XMODIFIERS", "SDL_IM_MODULE"):
        monkeypatch.delenv(name, raising=False)
    assert cli.configure_input_method() is True
    assert os.environ["GTK_IM_MODULE"] == "ibus"
    assert os.environ["XMODIFIERS"] == "@im=fcitx"

    monkeypatch.setattr(cli, "_fcitx_available", lambda: False)
    monkeypatch.delenv("XMODIFIERS", raising=False)
    assert cli.configure_input_method() is False
    assert "XMODIFIERS" not in os.environ


def test_flat_button_stays_compact_in_dialog_rows():
    from coco.flet import theme, widgets

    button = widgets.flat_button("取消", lambda: None, theme.DARK, compact=False)
    assert button.alignment is None
    assert isinstance(button.content, ft.Row)
    assert cast(Any, button.content).tight is True
    text = cast(Any, button.content).controls[0]
    assert isinstance(text, ft.Text)
    assert text.value == "取消"


def test_custom_code_editor_control_contract():
    from flet.controls.control_event import get_event_field_type
    from flet.controls.core.text import TextSelectionChangeEvent
    from coco.flet.code_editor import (
        CodeEditor,
        CodeLanguage,
        Issue,
        IssueType,
        NoteMarker,
    )

    control = CodeEditor(
        value="x = 1\n",
        language=CodeLanguage.PYTHON,
        issues=[Issue(line=0, message="boom", type=IssueType.ERROR)],
        notes=[
            NoteMarker(
                id="n1",
                line=1,
                end_line=2,
                note="检查边界",
                quoted="x = 1",
                selected=True,
            )
        ],
    )
    assert control._c == "CocoCodeEditor"
    assert cast(Any, get_event_field_type(control, "on_change")).__origin__ is ft.Event
    assert (
        cast(Any, get_event_field_type(control, "on_selection_change")).__origin__
        is TextSelectionChangeEvent
    )
    assert (
        cast(Any, get_event_field_type(control, "on_note_submit")).__origin__
        is ft.Event
    )
    assert "on_note_submit" in control.__dataclass_fields__
    assert "on_annotate" not in control.__dataclass_fields__
    assert control.notes[0].note == "检查边界"
    assert control.notes[0].selected is True
    assert callable(control.open_note)


@pytest.mark.anyio
async def test_editor_uses_code_editor_with_live_highlight_and_diff(tmp_path):
    from coco.flet.code_editor import CodeLanguage

    root = tmp_path / "proj"
    root.mkdir()
    source = root / "app.py"
    original = "def hi():\n    return 'ok'  # comment\n"
    source.write_text(original, encoding="utf-8")
    app, _page, _controller, _host, _modes = await build_app(root)
    app._tick()
    app._open_file(str(source.resolve()))
    app._tick()
    editor = app._editor_view(str(source.resolve()))
    assert editor._editor_box.visible is True
    assert editor._diff_box.visible is False
    assert editor._editor.disabled is False
    assert editor._editor.value == original
    assert editor._editor.language == CodeLanguage.PYTHON
    assert editor._editor.read_only is False
    assert editor._editor.gutter_style is not None
    assert editor._editor.gutter_style.show_line_numbers is True
    assert editor._editor.gutter_style.show_folding_handles is False

    editor._editor.value = "print('changed')\n"
    editor._changed()
    app._tick()
    assert editor.buffer.content == "print('changed')\n"
    assert editor._editor_box.visible is True
    assert editor.buffer.dirty is True
    editor._toggle_diff()
    app._tick()
    assert editor._diff_box.visible is True
    assert editor._editor_box.visible is False
    editor._toggle_diff()
    app._tick()
    assert editor._editor_box.visible is True


@pytest.mark.anyio
async def test_editor_annotations_capture_selection_and_send_to_agent(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    source = root / "app.py"
    content = "x = 1\ny = 2\n"
    source.write_text(content, encoding="utf-8")
    app, _page, controller, host, _modes = await build_app(root)
    app._tick()
    app._open_file(str(source.resolve()))
    app._tick()
    editor = app._editor_view(str(source.resolve()))
    rid = controller.runtime_order[0]

    start = content.index("x = 1")
    end = start + len("x = 1")
    editor._selection_changed(
        SimpleNamespace(
            selection=ft.TextSelection(base_offset=start, extent_offset=end),
            selected_text="x = 1",
        )
    )
    draft = editor.annotation_draft()
    assert draft["line"] == 1
    assert draft["end_line"] == 1
    assert draft["start_column"] == 1
    assert draft["end_column"] == 5
    assert draft["quoted"] == "x = 1"

    # The editor's inline note card submits directly, without a modal dialog.
    editor._note_submitted(
        SimpleNamespace(
            data={
                "note": "需要补充边界条件",
                "selection": {
                    "base_offset": start,
                    "extent_offset": end,
                    "directional": False,
                },
                "selected_text": "x = 1",
                "send": False,
            }
        )
    )
    app._tick()
    assert app._dialog_kind is None
    assert len(editor.annotations) == 1
    annotation = editor.annotations[0]
    assert annotation.relative == "app.py"
    assert annotation.line_label == "L1"
    assert annotation.quoted == "x = 1"
    assert annotation.note == "需要补充边界条件"
    assert len(editor._editor.notes) == 1
    inline = editor._editor.notes[0]
    assert inline.id == annotation.id
    assert inline.line == 1
    assert inline.end_line == 1
    assert inline.note == "需要补充边界条件"
    assert inline.quoted == "x = 1"
    assert inline.selected is False
    assert editor._annotations_box.visible is True
    card_texts = walk_texts(editor._annotations_box.content)
    assert any("L1" in text for text in card_texts)
    assert any("需要补充边界条件" in text for text in card_texts)
    assert any("发送全部 1" in text for text in card_texts)
    assert not any(text == "发送" for text in card_texts)

    # The annotation panel button puts the formatted annotation into the
    # session's composer draft without submitting a turn.
    workbench = app._workbench(rid)
    editor._send_annotation(annotation.id)
    await anyio.sleep(0.01)
    app._tick()
    assert host.ports[0].sent == []
    draft_text = workbench.state.draft
    assert "代码注解 · app.py · L1" in draft_text
    assert "x = 1" in draft_text
    assert "需要补充边界条件" in draft_text
    assert workbench.editor.value == draft_text
    assert any("需要补充边界条件" in text for text in walk_texts(workbench.control))

    # Empty note submissions are ignored and keep the existing annotations.
    editor._note_submitted(
        SimpleNamespace(
            data={
                "note": "   ",
                "selection": {"base_offset": start, "extent_offset": end},
                "selected_text": "x = 1",
                "send": True,
            }
        )
    )
    app._tick()
    assert len(editor.annotations) == 1
    assert host.ports[0].sent == []

    # Saving and sending from the inline card fills the composer immediately.
    second_start = content.index("y = 2")
    second_end = second_start + len("y = 2")
    editor._note_submitted(
        SimpleNamespace(
            data={
                "note": "第二行注解",
                "selection": {
                    "base_offset": second_start,
                    "extent_offset": second_end,
                    "directional": False,
                },
                "selected_text": "y = 2",
                "send": True,
            }
        )
    )
    await anyio.sleep(0.01)
    app._tick()
    assert app._dialog_kind is None
    assert len(editor.annotations) == 2
    assert [item.note for item in editor._editor.notes] == [
        "需要补充边界条件",
        "第二行注解",
    ]
    assert host.ports[0].sent == []
    draft_text = workbench.state.draft
    assert "x = 1" in draft_text
    assert "y = 2" in draft_text
    assert "第二行注解" in draft_text

    # Removing annotations updates the panel and inline markers.
    for item in list(editor.annotations):
        editor.remove_annotation(item.id)
    app._tick()
    assert editor.annotations == []
    assert editor._editor.notes == []
    assert editor._annotations_box.visible is False


@pytest.mark.anyio
async def test_restored_file_tabs_start_lsp(tmp_path, monkeypatch):
    root = tmp_path / "proj"
    root.mkdir()
    source = root / "app.py"
    source.write_text("x = 1\n", encoding="utf-8")
    path = str(source.resolve())
    created: list[Any] = []

    class RecordingLsp:
        def __init__(self, **_kwargs: Any) -> None:
            self.opened: list[str] = []
            created.append(self)

        def open_document(self, file_path: str, _text: str, _root: Any) -> None:
            self.opened.append(file_path)

        def diagnostics(self, _path: str) -> tuple[Any, ...]:
            return ()

        def status(self, _path: str) -> str:
            return ""

        def close(self) -> None:
            pass

    monkeypatch.setattr("coco.flet.app.LspManager", RecordingLsp)
    settings = GuiConfig(theme="dark", lsp=True)
    app, _page, _controller, _host, _modes = await build_app(root, config=settings)
    app._tick()
    app._open_file(path)
    app._tick()
    app._persist_layout(force=True)
    assert path in created[-1].opened

    app2, _page2, _controller2, _host2, _modes2 = await build_app(root, config=settings)
    assert path in created[-1].opened
    assert app2._lsp is created[-1]


@pytest.mark.anyio
async def test_list_overlay_renders_as_inline_menu_not_dialog(tmp_path):
    profile = _profile_resource("agent", current=True, namespace="runtime-1")
    app, page, controller, host, _modes = await build_app(
        tmp_path, resources=(profile,)
    )
    rid = controller.runtime_order[0]
    port = host.ports[0]
    controller.open_workbench(rid)
    app._tick()
    controller.open_kind_surface(rid, "Profile")
    app._tick()
    workbench = app._workbench(rid)
    assert workbench._overlay_menu_box.visible is True
    assert not page.dialogs
    assert any("profiles" in text for text in walk_texts(workbench._overlay_menu_box))
    assert any("agent" in text for text in walk_texts(workbench._overlay_menu_box))
    assert workbench.editor.visible is False

    # Activating a row sends the profile's select action as a ResourceIntent.
    menu = cast(Any, workbench._overlay_menu_box.content)
    rows = [
        control
        for control in walk_controls(menu)
        if getattr(control, "on_click", None) is not None
        and any("agent" in text for text in walk_texts(control))
    ]
    row = rows[0]
    row.on_click(None)
    await anyio.sleep(0.01)
    app._tick()
    sent = port.intents[-1]
    assert sent.op == "action"
    assert sent.kind == _definition("Profile").type
    assert sent.action == "select"
    assert sent.name == "agent"
    assert controller.views[rid].state.overlay is None
    assert workbench._overlay_menu_box.visible is False


@pytest.mark.anyio
async def test_editor_inline_note_submit_prepares_selection(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    source = root / "app.py"
    content = "x = 1\ny = 2\n"
    source.write_text(content, encoding="utf-8")
    app, _page, _controller, _host, _modes = await build_app(root)
    app._tick()
    app._open_file(str(source.resolve()))
    app._tick()
    editor = app._editor_view(str(source.resolve()))

    start = content.index("y = 2")
    end = start + len("y = 2")
    from flet.controls.control_event import Event
    from flet.utils.from_dict import from_dict

    event = from_dict(
        Event[type(editor._editor)],
        {
            "control": editor._editor,
            "name": "note_submit",
            "data": {
                "note": "第二行笔记",
                "selection": {
                    "base_offset": start,
                    "extent_offset": end,
                    "affinity": "downstream",
                    "directional": False,
                },
                "selected_text": "y = 2",
                "send": False,
            },
        },
    )
    editor._note_submitted(event)
    app._tick()
    assert app._dialog_kind is None
    assert editor._selection is not None
    assert editor._selection.base_offset == start
    assert editor._selection.extent_offset == end
    assert editor._editor.selection is editor._selection
    draft = editor.annotation_draft()
    assert draft["line"] == 2
    assert draft["end_line"] == 2
    assert draft["quoted"] == "y = 2"
    assert len(editor.annotations) == 1
    assert editor.annotations[0].note == "第二行笔记"
    assert editor._editor.notes[0].quoted == "y = 2"
    assert editor._editor.notes[0].line == 2


@pytest.mark.anyio
async def test_annotations_batch_management_and_session_targets(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    source = root / "app.py"
    content = "x = 1\ny = 2\nz = 3\n"
    source.write_text(content, encoding="utf-8")
    app, _page, controller, host, _modes = await build_app(root)
    app._tick()
    app._open_file(str(source.resolve()))
    app._tick()
    editor = app._editor_view(str(source.resolve()))
    rid1 = controller.runtime_order[0]

    def draft_for(line: int, quoted: str) -> dict[str, Any]:
        return {
            "path": str(source.resolve()),
            "relative": "app.py",
            "line": line,
            "end_line": line,
            "start_column": 1,
            "end_column": len(quoted),
            "quoted": quoted,
        }

    first = editor.add_annotation("第一条", draft=draft_for(1, "x = 1"))
    second = editor.add_annotation("第二条", draft=draft_for(2, "y = 2"))
    third = editor.add_annotation("第三条", draft=draft_for(3, "z = 3"))
    assert first is not None and second is not None and third is not None
    app._tick()
    texts = walk_texts(editor._annotations_box.content)
    assert any("全选" in text for text in texts)
    assert any("删除所选" in text for text in texts)
    assert any("清空" in text for text in texts)
    assert any("发送全部 3" in text for text in texts)
    assert editor.selected_annotations() == []

    editor.toggle_annotation_selected(second.id)
    assert [item.id for item in editor.selected_annotations()] == [second.id]
    assert [marker.selected for marker in editor._editor.notes] == [
        False,
        True,
        False,
    ]
    assert any(
        "发送所选 1" in text
        for text in walk_texts(editor._annotations_box.content)
    )
    editor.remove_selected_annotations()
    assert [item.id for item in editor.annotations] == [first.id, third.id]
    assert editor.selected_annotations() == []
    assert [marker.id for marker in editor._editor.notes] == [first.id, third.id]
    editor.select_all_annotations()
    assert len(editor.selected_annotations()) == 2
    editor.clear_annotation_selection()
    assert editor.selected_annotations() == []

    # A second session turns the send controls into session pickers.
    created_rid = await controller.new_session()
    assert created_rid is not None
    rid2 = created_rid
    app._tick()
    targets = editor._session_targets()
    assert len(targets) == 2
    control = editor._send_control(
        list(editor.annotations), "发送全部 2", app._tokens_current
    )
    assert isinstance(control, ft.PopupMenuButton)
    labels = [cast(Any, item.content).value for item in control.items]
    assert len(labels) == 2
    assert len(set(labels)) == 2
    first_index = next(
        index for index, (rid, _label) in enumerate(targets) if rid == rid1
    )
    assert control.items[first_index].on_click is not None
    cast(Any, control.items[first_index].on_click)(None)
    app._tick()
    workbench1 = app._workbench(rid1)
    assert "第一条" in workbench1.state.draft
    assert "第三条" in workbench1.state.draft
    assert "---" in workbench1.state.draft
    assert controller.active_runtime == rid1
    assert all(not port.sent for port in host.ports)

    # Single/batch sends can target the other session explicitly.
    editor.toggle_annotation_selected(first.id)
    editor._send_annotations(editor.selected_annotations(), rid2)
    app._tick()
    workbench2 = app._workbench(rid2)
    assert "第一条" in workbench2.state.draft
    assert controller.active_runtime == rid2

    # Inline send uses the current interaction session's composer draft.
    z_start = content.index("z = 3")
    editor._note_submitted(
        SimpleNamespace(
            data={
                "note": "指定会话笔记",
                "selection": {
                    "base_offset": z_start,
                    "extent_offset": z_start + len("z = 3"),
                    "directional": False,
                },
                "selected_text": "z = 3",
                "send": True,
            }
        )
    )
    app._tick()
    assert app._dialog_kind is None
    assert "指定会话笔记" in app._workbench(rid2).state.draft
    assert len(editor.annotations) == 3

    editor.clear_annotations()
    app._tick()
    assert editor.annotations == []
    assert editor._editor.notes == []
    assert editor._annotations_box.visible is False


@pytest.mark.anyio
async def test_notes_sidebar_aggregates_and_manages_cross_file_notes(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    first = root / "a.py"
    second = root / "b.py"
    content1 = "a = 1\nb = 2\n"
    content2 = "c = 3\nd = 4\n"
    first.write_text(content1, encoding="utf-8")
    second.write_text(content2, encoding="utf-8")
    app, _page, controller, host, _modes = await build_app(root)
    app._tick()
    first_path = str(first.resolve())
    second_path = str(second.resolve())

    app._open_file(first_path)
    app._tick()
    editor1 = app._editor_view(first_path)
    editor1._note_submitted(
        SimpleNamespace(
            data={
                "note": "第一条笔记",
                "selection": {"base_offset": 0, "extent_offset": 5},
                "selected_text": "a = 1",
                "send": False,
            }
        )
    )
    app._tick()

    app._open_file(second_path)
    app._tick()
    editor2 = app._editor_view(second_path)
    second_start = content2.index("d = 4")
    editor2._note_submitted(
        SimpleNamespace(
            data={
                "note": "第二条笔记",
                "selection": {
                    "base_offset": second_start,
                    "extent_offset": second_start + len("d = 4"),
                },
                "selected_text": "d = 4",
                "send": False,
            }
        )
    )
    app._tick()
    notes = app._notes_store.all_notes()
    assert [note.note for note in notes] == ["第一条笔记", "第二条笔记"]
    first_note, second_note = notes

    # Notes persist to the GUI state and survive closing/reopening the file.
    from coco.flet import config as gui_config

    saved = gui_config.load_notes()
    assert saved[first_path][0]["note"] == "第一条笔记"
    assert saved[second_path][0]["note"] == "第二条笔记"
    controller.close_file(first_path)
    app._tick()
    app._open_file(first_path)
    app._tick()
    editor1 = app._editor_view(first_path)
    assert [note.note for note in editor1.annotations] == ["第一条笔记"]

    # The notes sidebar lists every file's notes and supports cross-file actions.
    app._set_sidebar_mode("notes")
    app._tick()
    texts = walk_texts(app._sidebar_container.content)
    assert any("笔记 · 2" in text for text in texts)
    assert any("第一条笔记" in text for text in texts)
    assert any("第二条笔记" in text for text in texts)
    assert any("a.py" in text for text in texts)
    assert any("b.py" in text for text in texts)
    assert any("发送全部 2" in text for text in texts)

    app._toggle_note_selected(first_note.id)
    app._tick()
    assert app._note_selected_ids == {first_note.id}
    texts = walk_texts(app._sidebar_container.content)
    assert any("发送所选 1" in text for text in texts)

    # Jumping opens the owning file and selects the annotated range.
    app._jump_to_note(first_note.path, first_note)
    app._tick()
    assert controller.active_file == first_path
    assert app._sidebar_mode == "notes"
    view = app._editor_view(first_path)
    assert view._selection is not None
    assert (view._selection.base_offset, view._selection.extent_offset) == (0, 5)
    assert view._selected_text == "a = 1"

    # Sending selected notes across files fills the composer draft.
    rid = controller.runtime_order[0]
    app._send_annotations_to_composer(
        app._notes_store.selected(app._note_selected_ids), None
    )
    app._tick()
    draft = app._workbench(rid).state.draft
    assert "第一条笔记" in draft
    assert "a.py" in draft
    assert host.ports[0].sent == []

    # Removing the selected note leaves the other file's note intact.
    app._remove_selected_notes()
    app._tick()
    assert [note.note for note in app._notes_store.all_notes()] == ["第二条笔记"]
    assert all(note.note != "第一条笔记" for note in editor1.annotations)
    assert [note.note for note in editor2.annotations] == ["第二条笔记"]

    app._toggle_all_notes()
    app._tick()
    assert app._note_selected_ids == {second_note.id}
    assert any(
        "发送所选 1" in text
        for text in walk_texts(app._sidebar_container.content)
    )
    app._clear_notes()
    app._tick()
    assert app._notes_store.all_notes() == []
    assert editor1.annotations == []
    assert editor2.annotations == []
    assert app._note_selected_ids == set()
    texts = walk_texts(app._sidebar_container.content)
    assert any("暂无笔记" in text for text in texts)


def test_markdown_rendering_uses_active_theme_and_dark_code_theme():
    from coco.flet import render, theme

    theme.sync_tone_colors("dark")
    try:
        md = render.markdown(
            "```python\nx = 1\n```\n\n# title\n\n**bold**",
            code_theme="auto",
        )
        assert isinstance(md.code_theme, ft.MarkdownCustomCodeTheme)
        md_theme = cast(Any, md.code_theme)
        assert md_theme.root is not None
        assert md_theme.root.bgcolor == theme.DARK.bg_pane
        assert md.md_style_sheet is not None
        assert md.md_style_sheet.p_text_style is not None
        assert md.md_style_sheet.p_text_style.color == theme.DARK.text_primary
        assert md.code_style_sheet is not None
        assert md.code_style_sheet.codeblock_decoration is not None
        block = AgentBlock(code_theme="auto")
        assert isinstance(block._md.code_theme, ft.MarkdownCustomCodeTheme)
        block_theme = cast(Any, block._md.code_theme)
        assert block_theme.root is not None
        assert block_theme.root.bgcolor == theme.DARK.bg_pane

        theme.sync_tone_colors("light")
        light_md = render.markdown("x", code_theme="auto")
        light_theme = cast(Any, light_md.code_theme)
        assert light_theme.root is not None
        assert light_theme.root.bgcolor == theme.LIGHT.bg_pane
        explicit = render.markdown("x", code_theme="monokai")
        assert explicit.code_theme == ft.MarkdownCodeTheme.MONOKAI
    finally:
        theme.sync_tone_colors("dark")


@pytest.mark.anyio
async def test_transient_notices_are_toasts_not_transcript_blocks(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    app, page, controller, _host, _modes = await build_app(root)
    app._tick()
    rid = controller.runtime_order[0]
    view = controller.views[rid]
    before = len(view.state.blocks)
    app.show_notice("(文件有未保存修改)")
    assert len(view.state.blocks) == before
    toasts = [dialog for dialog in page.dialogs if isinstance(dialog, ft.SnackBar)]
    assert toasts
    assert any("文件有未保存修改" in text for text in walk_texts(toasts[-1].content))


@pytest.mark.anyio
async def test_markdown_file_renders_preview_and_toggles_to_editor(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    source = root / "README.md"
    source.write_text("# 标题\n\n**加粗** 内容\n", encoding="utf-8")
    app, _page, _controller, _host, _modes = await build_app(root)
    app._tick()
    path = str(source.resolve())
    app._open_file(path)
    app._tick()
    editor = app._editor_view(path)
    assert editor._preview_box.visible is True
    assert editor._editor_box.visible is False
    assert isinstance(editor._preview_markdown, ft.Markdown)
    assert editor._preview_markdown.value == "# 标题\n\n**加粗** 内容\n"

    # The toolbar toggle switches between editing the source and preview.
    editor._toggle_preview()
    app._tick()
    assert editor._editor_box.visible is True
    assert editor._preview_box.visible is False
    editor._editor.value = "## 修改后的文档\n"
    editor._changed()
    editor._toggle_preview()
    app._tick()
    assert editor._preview_box.visible is True
    assert editor._preview_markdown.value == "## 修改后的文档\n"


@pytest.mark.anyio
async def test_theme_toggle_keeps_editor_annotations_and_pending_attachments(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    source = root / "app.py"
    source.write_text("x = 1\n", encoding="utf-8")
    app, _page, controller, _host, _modes = await build_app(root)
    app._tick()
    path = str(source.resolve())
    app._open_file(path)
    app._tick()
    editor = app._editor_view(path)
    editor.add_annotation("保留这条注解")
    rid = controller.runtime_order[0]
    workbench = app._workbench(rid)
    workbench._pending_paths.append(str(root / "shot.png"))
    app._apply_theme("light")
    app._render()
    app._tick()
    restored = app._editor_view(path)
    assert [item.note for item in restored.annotations] == ["保留这条注解"]
    assert [marker.note for marker in restored._editor.notes] == ["保留这条注解"]
    assert app._workbench(rid)._pending_paths == [str(root / "shot.png")]


@pytest.mark.anyio
async def test_close_right_closes_an_open_inbox(tmp_path):
    app, _page, controller, _host, _modes = await build_app(tmp_path)
    app._tick()
    app._toggle_inbox()
    app._tick()
    assert controller.inbox_open is True
    app._close_right()
    app._tick()
    assert controller.inbox_open is False
    app._toggle_inbox()
    app._tick()
    assert controller.inbox_open is True
    assert app._context_container.visible is True


@pytest.mark.anyio
async def test_dock_panels_swap_sides_and_split_workspace(tmp_path):
    app, _page, controller, _host, _modes = await build_app(tmp_path)
    app._tick()
    assert app._panel_sides == {"sidebar": "left", "context": "right"}
    assert app._body_row is not None
    assert cast(Any, app._body_row.controls[0]).content is app._sidebar_container
    assert cast(Any, app._body_row.controls[-1]).content is app._context_container

    # Dropping the context panel on the sidebar swaps their sides.
    event = SimpleNamespace(src=SimpleNamespace(data="context"))
    app._dock_dropped(event, "sidebar")
    assert app._panel_sides == {"sidebar": "right", "context": "left"}
    assert app._body_row is not None
    assert cast(Any, app._body_row.controls[0]).content is app._context_container
    assert cast(Any, app._body_row.controls[-1]).content is app._sidebar_container

    # A context panel on the left grows when dragged right.
    app._start_right_drag(SimpleNamespace(global_position=SimpleNamespace(x=100)))
    app._update_right_drag(SimpleNamespace(global_position=SimpleNamespace(x=150)))
    app._end_right_drag()
    assert app._context_container.width == 390

    # Splitting the workspace shows two session panes with a draggable ratio.
    rid1 = controller.runtime_order[0]
    rid2 = await controller.new_session()
    await anyio.sleep(0.01)
    controller.open_workbench(rid1)
    app._tick()
    assert rid2 is not None
    app._toggle_split()
    app._tick()
    assert app._split_runtime == rid2
    workspace = controller.workspace
    assert isinstance(workspace.root, SplitNode)
    split_node = workspace.root
    assert split_node.axis == "horizontal"
    assert len(workspace.panes()) == 2
    split_row = app._split_controls[split_node.id]
    assert len(getattr(split_row, "controls", [])) == 3
    app._start_split_drag(split_node.id, 0, SimpleNamespace(global_position=SimpleNamespace(x=1000)))
    app._update_split_drag(split_node.id, 0, SimpleNamespace(global_position=SimpleNamespace(x=1100)))
    assert split_node.ratios[0] > 0.5
    children = app._split_children[split_node.id]
    assert cast(int, children[0].expand) > cast(int, children[1].expand)
    app._end_split_drag(split_node.id, 0)
    app._tick()
    assert split_node.ratios[0] > 0.5

    app._toggle_split()
    app._tick()
    assert app._split_runtime is None
    assert isinstance(workspace.root, Pane)
    assert {tab.ref for tab in workspace.root.tabs} == {rid1, rid2}


@pytest.mark.anyio
async def test_split_panes_keep_independent_drafts_and_shortcut_targets(tmp_path):
    app, _page, controller, host, _modes = await build_app(tmp_path)
    rid1 = controller.runtime_order[0]
    rid2 = await controller.new_session()
    await anyio.sleep(0.01)
    assert rid2 is not None
    controller.open_workbench(rid1)
    app._tick()
    app._toggle_split()
    app._tick()
    wb1 = app._workbench(rid1)
    wb2 = app._workbench(rid2)
    workspace = controller.workspace
    loc1 = workspace.find("session", rid1)
    loc2 = workspace.find("session", rid2)
    assert loc1 is not None and loc2 is not None
    pane1, pane2 = loc1[0], loc2[0]
    assert pane1.id != pane2.id
    assert app._pane_bodies[pane1.id].content is wb1.control
    assert app._pane_bodies[pane2.id].content is wb2.control

    # Typing in each pane updates only that pane's draft and rerendering keeps
    # the split containers (and focus) stable.
    wb1.editor.value = "left draft"
    wb1._editor_changed()
    wb2.editor.value = "right draft"
    wb2._editor_changed()
    app._tick()
    assert wb1.editor.value == "left draft"
    assert wb2.editor.value == "right draft"
    assert wb1.state.draft == "left draft"
    assert wb2.state.draft == "right draft"
    assert app._pane_bodies[pane1.id].content is wb1.control
    assert app._pane_bodies[pane2.id].content is wb2.control

    # Focusing the right pane routes shortcuts to it, not to the active left one.
    wb2._remember("right old")
    wb2.editor.value = "right draft"
    wb2._editor_changed()
    wb2._editor_focus()
    assert app._focused_runtime == rid2
    focused_pane = workspace.focused_pane()
    assert focused_pane is not None and focused_pane.id == pane2.id
    app._on_keyboard(key("p", ctrl=True))
    assert wb2.editor.value == "right old"
    assert wb1.editor.value == "left draft"

    view2 = controller.views[rid2]
    view2.turn_started()
    app._tick()
    app._on_keyboard(key("Escape"))
    assert host.ports[1].cancel_count == 1
    assert host.ports[0].cancel_count == 0
    view2.turn_finished()


@pytest.mark.anyio
async def test_sidebar_and_context_resize_by_dragging_splitters(tmp_path):
    app, page, _controller, _host, _modes = await build_app(tmp_path)
    app._tick()
    assert app._sidebar_container.width == 248
    assert app._context_container.width == 340

    app._start_sidebar_drag(SimpleNamespace(global_position=SimpleNamespace(x=100)))
    app._update_sidebar_drag(SimpleNamespace(global_position=SimpleNamespace(x=150)))
    app._end_sidebar_drag()
    assert app._sidebar_container.width == 298
    app._start_sidebar_drag(SimpleNamespace(global_position=SimpleNamespace(x=100)))
    app._update_sidebar_drag(SimpleNamespace(global_position=SimpleNamespace(x=1000)))
    app._end_sidebar_drag()
    assert app._sidebar_container.width == 420

    app._start_right_drag(SimpleNamespace(global_position=SimpleNamespace(x=1000)))
    app._update_right_drag(SimpleNamespace(global_position=SimpleNamespace(x=900)))
    app._end_right_drag()
    assert app._context_container.width == 440

    # Dialogs reserve the customized panel widths.
    app.open_palette()
    dialog = page.dialogs[-1]
    assert dialog.inset_padding.left == 420 + 16
    assert dialog.inset_padding.right == 440 + 16
    assert dialog.content is not None and dialog.content.width <= 1440 - 420 - 440 - 72


@pytest.mark.anyio
async def test_page_resize_updates_breakpoint_layout(tmp_path):
    app, _page, controller, _host, _modes = await build_app(tmp_path)
    app._tick()
    assert app._sidebar_container.visible is True
    assert app._context_container.visible is True

    app._on_page_resize(SimpleNamespace(width=960.0, height=700.0))
    assert app._sidebar_container.visible is False
    assert app._context_container.visible is False
    assert controller.viewport_width == 960

    app._on_page_resize(SimpleNamespace(width=1440.0, height=900.0))
    assert app._sidebar_container.visible is True
    assert app._context_container.visible is True
    assert controller.viewport_width == 1440


@pytest.mark.anyio
async def test_compact_width_reflows_appbar_workbench_editor_and_split(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    source_dir = root / "src"
    source_dir.mkdir()
    source = source_dir / "app.py"
    source.write_text("def hi():\n    return 1\n", encoding="utf-8")
    app, _page, controller, _host, _modes = await build_app(root, width=700, height=700)
    app._tick()
    bar_texts = walk_texts(app._app_bar.content)
    assert "coco" not in bar_texts
    assert "+ 新建" not in bar_texts
    assert "搜索项目、会话、命令…" not in bar_texts
    assert app._crumb_text.expand is True

    rid1 = controller.runtime_order[0]
    controller.open_workbench(rid1)
    app._tick()
    workbench = app._workbench(rid1)
    assert workbench._hint_right.value == "Enter 发送 · / 命令 · @ 文件"
    assert cast(int, workbench.model_selector.width) <= 260
    assert all("feat/flet-gui" not in text for text in walk_texts(workbench._meta_left))

    # Resize further: compact workbench hides secondary hints and clamps panels.
    app._on_page_resize(SimpleNamespace(width=480, height=640))
    app._tick()
    assert app._sidebar_container.visible is False
    assert workbench._hint_right.value == "/ 命令 · @ 文件"
    assert cast(Any, workbench._composer.padding).left == 10
    assert cast(Any, workbench._transcript_box.padding).left == 12

    # Opening a file at compact width drops the relative path and keeps actions scrollable.
    app._open_file(str(source.resolve()))
    app._tick()
    editor = app._editor_view(str(source.resolve()))
    assert editor.available_width is not None and editor.available_width < 620
    assert cast(Any, editor._header_box.padding).left == 10
    assert not any(text == "src/app.py" for text in walk_texts(editor._header_box))
    assert editor._header_controls(app._tokens_current).scroll is not None
    # Narrow workspaces show one pane at a time with a switcher.
    workspace = controller.workspace
    code_pane = workspace.code_pane()
    session_pane = workspace.session_pane()
    assert code_pane is not None and session_pane is not None
    assert app._workspace_switcher.visible is True
    assert app._workspace_host.content is app._pane_wrappers[code_pane.id]
    assert app._pane_wrappers[code_pane.id].content is app._pane_targets[code_pane.id]
    switcher_texts = walk_texts(app._workspace_switcher.content)
    assert any("会话" in text for text in switcher_texts)
    assert any("代码" in text for text in switcher_texts)
    app._focus_workspace_pane("session")
    app._tick()
    assert app._workspace_host.content is app._pane_wrappers[session_pane.id]
    assert app._pane_wrappers[session_pane.id].content is app._pane_targets[session_pane.id]
    app._focus_workspace_pane("code")
    app._tick()
    assert app._workspace_host.content is app._pane_wrappers[code_pane.id]
    assert app._pane_wrappers[code_pane.id].content is app._pane_targets[code_pane.id]

    # Narrow split still uses the pane switcher; widening restores the full tree.
    controller.open_workbench(rid1)
    rid2 = await controller.new_session()
    await anyio.sleep(0.01)
    assert rid2 is not None
    controller.open_workbench(rid1)
    app._tick()
    app._toggle_split()
    app._tick()
    assert isinstance(workspace.root, SplitNode)
    assert len(workspace.panes()) >= 3
    focused = workspace.focused_pane()
    assert focused is not None
    assert app._workspace_host.content is app._pane_wrappers[focused.id]
    assert app._pane_wrappers[focused.id].content is app._pane_targets[focused.id]
    switcher_texts = walk_texts(app._workspace_switcher.content)
    assert any("会话" in text for text in switcher_texts)

    # Back to wide: the same panes render as a recursive split row/column.
    app._on_page_resize(SimpleNamespace(width=1440, height=900))
    app._tick()
    assert app._workspace_switcher.visible is False
    split_controls = app._split_controls[workspace.root.id]
    assert len(getattr(split_controls, "controls", [])) >= 3


@pytest.mark.anyio
async def test_inbox_toggles_the_context_column(tmp_path):
    app, _page, controller, _host, _modes = await build_app(tmp_path)
    app._tick()
    assert controller.inbox_open is False
    assert any("Inspector" in text for text in walk_texts(app._context_container.content))

    app._toggle_inbox()
    app._tick()
    assert controller.inbox_open is True
    inbox_texts = walk_texts(app._context_container.content)
    assert any("◎" in text for text in inbox_texts)
    assert any("收件箱" in text for text in inbox_texts)
    assert any("全部 0" in text for text in inbox_texts)

    app._toggle_inbox()
    app._tick()
    assert controller.inbox_open is False
    assert any("Inspector" in text for text in walk_texts(app._context_container.content))


@pytest.mark.anyio
async def test_dialogs_fit_between_the_sidebar_and_context_column(tmp_path):
    app, page, _controller, _host, _modes = await build_app(tmp_path, width=1100)
    app.open_palette()
    dialog = page.dialogs[-1]
    assert dialog.scrollable is True
    assert dialog.inset_padding.left == 224 + 16
    assert dialog.inset_padding.right == 16
    assert dialog.content is not None and dialog.content.width == 560
    app.close_palette()

    # With the right context open, the dialog shrinks to the remaining center width.
    app._on_keyboard(key("g", ctrl=True))
    app._tick()
    assert app._context_container.visible is True
    app.open_palette()
    dialog = page.dialogs[-1]
    assert dialog.inset_padding.left == 224 + 16
    assert dialog.inset_padding.right == 340 + 16
    assert dialog.content is not None and dialog.content.width == 1100 - 224 - 340 - 72
    app.close_palette()

    # Wide window keeps preferred widths and reserves both side columns.
    wide_app, wide_page, _wide_controller, _wide_host, _wide_modes = await build_app(tmp_path)
    wide_app.open_palette()
    wide_dialog = wide_page.dialogs[-1]
    assert wide_dialog.inset_padding.left == 248 + 16
    assert wide_dialog.inset_padding.right == 340 + 16
    assert wide_dialog.content is not None and wide_dialog.content.width == 560


@pytest.mark.anyio
async def test_open_dialogs_resize_and_reposition_with_the_window(tmp_path):
    app, page, controller, _host, _modes = await build_app(tmp_path, width=1100, height=800)
    app._tick()
    app.open_palette()
    dialog = page.dialogs[-1]
    assert dialog.content is not None
    assert dialog.content.width == 560
    app._on_page_resize(SimpleNamespace(width=480.0, height=520.0))
    app._tick()
    assert dialog.inset_padding.left == 12
    assert dialog.inset_padding.right == 12
    assert dialog.inset_padding.top == 12
    assert dialog.content.width == 480 - 56
    assert dialog.content.height == 420
    assert app._palette_holder is not None
    assert app._palette_holder.width == 480 - 56
    assert app._palette_holder.height == 350
    app.close_palette()

    rid = controller.runtime_order[0]
    controller.open_workbench(rid)
    app._on_page_resize(SimpleNamespace(width=480.0, height=300.0))
    app._tick()
    app._show_text_dialog("detail", "body")
    dialog = page.dialogs[-1]
    assert app._dialog_kind == "text"
    assert dialog.content is not None
    assert dialog.content.width == 480 - 56
    assert dialog.content.height == 300 - 24 - 60
    app._on_page_resize(SimpleNamespace(width=360.0, height=240.0))
    app._tick()
    assert dialog.content.width == 360 - 56
    assert dialog.content.height == 240 - 24 - 60
    assert dialog.inset_padding.left == 12
    assert dialog.inset_padding.top == 12


@pytest.mark.anyio
async def test_narrow_width_hides_right_context_and_toggles(tmp_path):
    app, _page, controller, _host, _modes = await build_app(tmp_path, width=1100)
    assert app._sidebar_container.visible is True
    assert app._sidebar_container.width == 224
    assert app._context_container.visible is False
    app._on_keyboard(key("g", ctrl=True))
    app._tick()
    assert app._context_container.visible is True
    app._on_keyboard(key("g", ctrl=True))
    app._tick()
    assert app._context_container.visible is False
    # Toggling inbox opens the context column even on a narrow window.
    app._toggle_inbox()
    app._tick()
    assert controller.inbox_open is True
    assert app._context_container.visible is True
    # Ctrl+B collapses the sidebar.
    app._on_keyboard(key("b", ctrl=True))
    app._tick()
    assert app._sidebar_container.visible is False
    app._on_keyboard(key("b", ctrl=True))
    app._tick()
    assert app._sidebar_container.visible is True


# -- runtime view thread dispatch and snapshot --------------------------------


def test_runtime_view_delivers_calls_through_dispatcher_thread_safely():
    registry = ProjectRegistry.load(initial_root="/tmp", profile="agent")
    controller = FrontController(config=GuiConfig(theme="dark"), registry=registry)
    dispatcher = Dispatcher()
    loop = DeferredLoop()
    dispatcher.bind(loop)
    ref = RuntimeRef(runtime="rt-1", profile="agent")
    port = FakePort(ref)
    view = FletRuntimeView(ref, port, controller, dispatcher=dispatcher)
    snapshot = FrontSnapshot(
        ref=RuntimeRef(runtime="rt-1", profile="agent", session="s1"),
    )

    worker = threading.Thread(target=view.configure, args=(snapshot,))
    worker.start()
    worker.join(1.0)
    assert loop.callbacks
    assert view.state.connected is False
    assert loop.run_all() >= 1
    assert view.state.connected is True
    assert view.state.session == "s1"
    assert view.state.status_left == ("model", "review")
    assert view.state.status_right == ("ctx", "tok", "state")

    # Streaming calls cross the same seam and stay buffered until the tick.
    worker = threading.Thread(target=view.show_delta, args=("hello",))
    worker.start()
    worker.join(1.0)
    assert view.state.live is None
    loop.run_all()
    assert view.state.live is not None
    assert view.state.live.text == ""
    assert view.state.pending_live == "hello"
    view.state.flush()
    assert view.state.live.text == "hello"

    # An immediate loop delivers synchronously from another thread.
    immediate = Dispatcher()
    immediate.bind(ImmediateLoop())
    view2 = FletRuntimeView(ref, port, controller, dispatcher=immediate)
    view2.configure(snapshot)
    assert view2.state.connected is True and view2.state.session == "s1"


def test_runtime_view_outbox_coalesces_stream_chunks_and_keeps_order():
    registry = ProjectRegistry.load(initial_root="/tmp", profile="agent")
    controller = FrontController(config=GuiConfig(theme="dark"), registry=registry)
    dispatcher = Dispatcher()
    loop = DeferredLoop()
    dispatcher.bind(loop)
    ref = RuntimeRef(runtime="rt-1", profile="agent")
    view = FletRuntimeView(ref, FakePort(ref), controller, dispatcher=dispatcher)
    view.configure(FrontSnapshot(ref=ref))
    loop.run_all()

    # A burst from the runtime thread costs one UI-loop callback; adjacent
    # chunks merge and ordering against non-stream calls is preserved.
    for chunk in ("a", "b", "c"):
        view.show_delta(chunk)
    view.show_reasoning("think ")
    view.show_reasoning("hard")
    view.show_delta("d")
    view.finish_assistant("final")
    assert len(loop.callbacks) == 1
    loop.run_all()
    assert loop.callbacks == []
    assert view.state.live is None
    agent_blocks = [block for block in view.state.blocks if isinstance(block, AgentBlock)]
    assert [block.text for block in agent_blocks] == ["final"]
    reasoning = next(
        block for block in view.state.blocks if isinstance(block, ReasoningBlock)
    )
    assert reasoning.result == "think hard"


def test_runtime_view_restart_discards_the_live_block():
    """The RETRY boundary removes a rejected attempt's streamed block before
    the replacement call streams, so the two never merge."""
    registry = ProjectRegistry.load(initial_root="/tmp", profile="agent")
    controller = FrontController(config=GuiConfig(theme="dark"), registry=registry)
    dispatcher = Dispatcher()
    dispatcher.bind(ImmediateLoop())
    ref = RuntimeRef(runtime="rt-1", profile="agent")
    view = FletRuntimeView(ref, FakePort(ref), controller, dispatcher=dispatcher)
    view.configure(FrontSnapshot(ref=ref))
    view.turn_started()
    view.show_delta("rejected attempt")
    assert view.state.live is not None

    view.restart_assistant()
    assert view.state.live is None
    assert view.state.pending_live == ""
    assert not [b for b in view.state.blocks if isinstance(b, AgentBlock)]

    view.show_delta("accepted")
    view.finish_assistant("accepted")
    agent_blocks = [b for b in view.state.blocks if isinstance(b, AgentBlock)]
    assert [block.text for block in agent_blocks] == ["accepted"]


def test_runtime_view_restart_collapses_reasoning_and_clears_pending_flush():
    """A retry after reasoning keeps the thinking as a collapsed historical
    block, while the rejected body's buffered chunk is discarded."""
    registry = ProjectRegistry.load(initial_root="/tmp", profile="agent")
    controller = FrontController(config=GuiConfig(theme="dark"), registry=registry)
    dispatcher = Dispatcher()
    dispatcher.bind(ImmediateLoop())
    ref = RuntimeRef(runtime="rt-1", profile="agent")
    view = FletRuntimeView(ref, FakePort(ref), controller, dispatcher=dispatcher)
    view.configure(FrontSnapshot(ref=ref))
    view.turn_started()
    view.show_reasoning("first thought")
    assert view.state.reasoning is not None
    view.show_delta("rejected body")
    assert view.state.reasoning is None
    assert view.state.pending_live == "rejected body"

    view.restart_assistant()
    assert view.state.live is None
    assert view.state.pending_live == ""
    reasoning = [b for b in view.state.blocks if isinstance(b, ReasoningBlock)]
    assert reasoning and reasoning[-1].result == "first thought"
    assert not [b for b in view.state.blocks if isinstance(b, AgentBlock)]

    view.show_delta("accepted body")
    view.finish_assistant("accepted body")
    agent_blocks = [b for b in view.state.blocks if isinstance(b, AgentBlock)]
    assert [block.text for block in agent_blocks] == ["accepted body"]


@pytest.mark.anyio
async def test_resources_configure_model_tasks_commands_status_and_inspector(tmp_path):
    session = _session_resource(
        "sess-1", title="chat", model="local/fast", namespace="runtime-1"
    )
    model = _model_resource(
        "local/fast", label="local / fast (echo-1)", namespace="runtime-1"
    )
    commands = (
        _resource(
            "Command",
            "model",
            namespace="runtime-1",
            spec={"name": "model", "summary": "switch the model", "source": "runtime"},
        ),
        _resource(
            "Command",
            "new",
            namespace="runtime-1",
            spec={"name": "new", "summary": "start a fresh session", "source": "runtime"},
        ),
    )
    task = _resource(
        "Task",
        "t1",
        namespace="runtime-1",
        spec={"command": "pytest -q", "cwd": str(tmp_path), "session": "sess-1"},
        status={
            "state": "running",
            "exit_code": None,
            "started_at": 1.0,
            "finished_at": None,
            "log_tail": "",
        },
    )
    usage = _resource(
        "SessionUsage",
        "usage",
        namespace="sess-1",
        status={
            "session": "sess-1",
            "input_tokens": 1500,
            "output_tokens": 500,
            "last_input_tokens": 1500,
            "peak_input_tokens": 1500,
            "context_window": 10000,
            "headroom": 8500,
            "calls": 1,
        },
    )
    app, _page, controller, host, _modes = await build_app(
        tmp_path, resources=(session, model, *commands, task, usage)
    )
    rid = controller.runtime_order[0]
    port = host.ports[0]
    assert controller.model_label(rid) == "local / fast (echo-1)"
    assert controller.summary(rid).model == "local / fast (echo-1)"
    catalog = controller.command_catalog(rid)
    assert ("model", "switch the model") in catalog
    assert ("new", "start a fresh session") in catalog
    assert ("export", "write the transcript to a Markdown file") in catalog

    controller.open_workbench(rid)
    app._tick()
    assert "model local / fast (echo-1)" in app._status_text.value
    assert "ctx 1500/10000" in app._status_text.value
    assert "tok 1500/500" in app._status_text.value
    assert tmp_path.name in app._breadcrumb(app.tokens)

    # The aggregate inbox carries the running task; its stop action is an intent.
    decision = controller.inbox_views("decision")
    assert any(item.kind == _definition("Task").type for item in decision)
    task_view = next(item for item in decision if item.kind == _definition("Task").type)
    controller.trigger_action(
        rid, task_view, task_view.view.data["actions"][0]
    )
    await anyio.sleep(0.01)
    app._tick()
    assert port.intents[-1].action == "stop"
    assert port.intents[-1].kind == _definition("Task").type
    assert port.intents[-1].name == "t1"

    # The Inspector groups every declared inspector view by kind.
    app._tick()
    assert app._context_container.content is not None
    texts = walk_texts(app._context_container.content)
    assert any("pytest -q" in text for text in texts)
    assert any("Task" in text for text in texts)
    assert any("usage" in text for text in texts)
    assert any("input" in text for text in texts)
    assert not any("Changes" in text for text in texts)


# -- streaming, tools, changes, export ----------------------------------------


@pytest.mark.anyio
async def test_streaming_reply_reasoning_inline_tool_and_change_views(tmp_path):
    app, page, controller, host, _modes = await build_app(tmp_path)
    rid = controller.runtime_order[0]
    port = host.ports[0]
    view = controller.views[rid]
    controller.open_workbench(rid)
    app._tick()

    view.turn_started()
    view.show_reasoning("thinking about it")
    app._tick()
    assert view.state.reasoning is not None
    assert view.state.state == "thinking"
    view.show_delta("hello **world**")
    app._tick()
    assert view.state.live is not None
    assert view.state.live.text == "hello **world**"
    reasoning = next(block for block in view.state.blocks if isinstance(block, ReasoningBlock))
    assert not reasoning.expanded
    view.finish_assistant("hello **world**")
    view.turn_finished()
    app._tick()
    assert view.state.live is None
    assert isinstance(view.state.blocks[-1], AgentBlock)
    assert view.state.blocks[-1].text == "hello **world**"
    assert view.state.state == "ready"

    # Tool rows and file changes come from projected inline surface views.
    call = _resource(
        "ToolCall",
        "call-1",
        namespace="sess-1",
        version=1,
        spec={"session": "sess-1", "call": "c1", "tool": "read_file", "args": {}},
        status={
            "phase": "succeeded",
            "headline": "README.md",
            "meta": "96 lines",
            "detail": "96 lines",
            "body": "done",
            "failed": False,
            "duration": 0.2,
            "syntax": "text",
        },
    )
    change = _resource(
        "Change",
        "change-1",
        namespace="sess-1",
        version=2,
        spec={
            "session": "sess-1",
            "path": "a.py",
            "verb": "edited",
            "added": 1,
            "removed": 1,
            "patch": "--- a/a.py\n+++ b/a.py\n@@\n-x\n+y",
            "order": 1,
        },
        status={"turn": "1"},
    )
    port.push_resource("added", call)
    port.push_resource("added", change)
    app._tick()
    workbench = app._workbench(rid)
    transcript_texts = walk_texts(workbench._transcript)
    assert any("README.md" in text for text in transcript_texts)
    assert any("96 lines" in text for text in transcript_texts)
    assert any("a.py" in text for text in transcript_texts)
    assert any("edited" in text for text in transcript_texts)
    assert any("done" in text for text in transcript_texts)

    # The Change resource also projects an inspector view into the context bar.
    app._tick()
    inspector_texts = walk_texts(app._context_container.content)
    assert any("a.py" in text for text in inspector_texts)
    assert any("Change" in text for text in inspector_texts)
    assert any("added" in text for text in inspector_texts)

    out = tmp_path / "out.md"
    view.show_user_now("change it")
    app._tick()
    app._workbench(rid).export_transcript(str(out))
    app._tick()
    text = out.read_text(encoding="utf-8")
    assert "change it" in text
    toasts = [dialog for dialog in page.dialogs if isinstance(dialog, ft.SnackBar)]
    assert any(
        "exported transcript" in message
        for dialog in toasts
        for message in walk_texts(dialog.content)
    )


@pytest.mark.anyio
async def test_streaming_chunks_do_not_force_full_render_each_tick(tmp_path):
    app, _page, controller, _host, _modes = await build_app(tmp_path)
    rid = controller.runtime_order[0]
    view = controller.views[rid]
    controller.open_workbench(rid)
    view.turn_started()
    app._tick()
    view.show_delta("a")
    app._tick()
    assert view.state.live is not None and view.state.live.text == "a"

    calls: list[int] = []
    original_render = app._render

    def counting_render() -> None:
        calls.append(1)
        original_render()

    app._render = counting_render
    sidebar_content_id = id(app._sidebar_container.content)
    context_content_id = id(app._context_container.content)
    workbench = app._workbench(rid)
    transcript_id = id(workbench._transcript)
    transcript_controls_id = id(workbench._transcript.controls)
    tab_row = next(iter(app._pane_tab_bars.values())).content
    for _ in range(4):
        view.show_delta("b")
        app._tick()
    # Incremental chunks update the live block controls in place; no full
    # sidebar/workbench rebuild per tick.
    assert calls == []
    assert view.state.live is not None and view.state.live.text == "abbbb"
    assert id(app._sidebar_container.content) == sidebar_content_id
    assert id(app._context_container.content) == context_content_id
    assert id(workbench._transcript) == transcript_id
    assert id(workbench._transcript.controls) == transcript_controls_id
    assert next(iter(app._pane_tab_bars.values())).content is tab_row

    # A lightweight periodic rebuild still refreshes timers/header once a second,
    # while the cached sidebar, inspector, tab strip and transcript controls
    # stay mounted so their scrollbars do not remount and flicker.
    for _ in range(8):
        view.show_delta("c")
        app._tick()
    assert len(calls) == 1
    assert id(app._sidebar_container.content) == sidebar_content_id
    assert id(app._context_container.content) == context_content_id
    assert id(workbench._transcript.controls) == transcript_controls_id
    assert next(iter(app._pane_tab_bars.values())).content is tab_row
    app._render()
    assert id(app._context_container.content) == context_content_id
    assert next(iter(app._pane_tab_bars.values())).content is tab_row
    view.turn_finished()
    app._tick()


@pytest.mark.anyio
async def test_streaming_front_events_do_not_dirty_app(tmp_path):
    app, _page, controller, host, _modes = await build_app(tmp_path)
    rid = controller.runtime_order[0]
    controller.open_workbench(rid)
    app._tick()
    assert app._dirty is False
    calls: list[int] = []
    original_render = app._render

    def counting_render() -> None:
        calls.append(1)
        original_render()

    app._render = counting_render
    for kind in (EventKind.ASSISTANT_DELTA, EventKind.ASSISTANT_REASONING):
        host.ports[0].emit(Event(kind=kind, detail={"text": "chunk"}))
    # Streaming events are logged for the controller but never force a full
    # app/sidebar rebuild; the runtime view's outbox updates the transcript.
    assert app._dirty is False
    app._tick()
    assert calls == []
    assert len(controller._events_log) == 2
    host.ports[0].emit(Event(kind=EventKind.ASSISTANT_FINISHED, detail={"reply": "done"}))
    assert app._dirty is True


@pytest.mark.anyio
async def test_plain_tool_body_renders_with_its_manifest_format(tmp_path):
    app, _page, controller, host, _modes = await build_app(tmp_path)
    rid = controller.runtime_order[0]
    controller.open_workbench(rid)
    app._tick()
    call = _resource(
        "ToolCall",
        "call-1",
        namespace="sess-1",
        spec={"session": "sess-1", "call": "c1", "tool": "run_command", "args": {}},
        status={
            "phase": "succeeded",
            "headline": "run_command",
            "meta": "",
            "detail": "",
            "body": "hello output",
            "failed": False,
            "duration": None,
            "syntax": "text",
        },
    )
    host.ports[0].push_resource("added", call)
    app._tick()
    workbench = app._workbench(rid)
    transcript = walk_texts(workbench._transcript)
    assert any("hello output" in text for text in transcript)


# -- approvals / inbox --------------------------------------------------------


def _approval_resource(
    name: str = "a1",
    *,
    namespace: str = "sess-1",
    decision: str = "pending",
    version: int = 1,
    question: str = "run_command  pytest -q tests/test_parser.py",
) -> Resource:
    return _resource(
        "Approval",
        name,
        namespace=namespace,
        version=version,
        spec={
            "session": "sess-1",
            "call": "c1",
            "tool": "run_command",
            "preview": question,
            "facts": {"cwd": "/w", "read_only": False},
            "question": question,
        },
        status={"decision": decision},
    )


@pytest.mark.anyio
async def test_composer_toolbar_icons_are_wired_and_picker_adds_images(tmp_path):
    import base64

    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Y9Zl7sAAAAASUVORK5CYII="
    )
    shot = tmp_path / "shot.png"
    shot.write_bytes(png)
    app, page, controller, _host, _modes = await build_app(tmp_path)
    rid = controller.runtime_order[0]
    controller.open_workbench(rid)
    app._tick()
    wb = app._workbench(rid)

    assert not hasattr(wb, "mic_button")
    assert wb.approvals_button.on_click is not None
    assert wb.usage_button.on_click is None
    tip = wb.usage_button.tooltip
    assert isinstance(tip, ft.Tooltip)
    assert tip.trigger_mode == ft.TooltipTriggerMode.TAP
    assert "上下文用量" in tip.message

    # The context ring shows a tooltip/toast tip; it never opens the right sidebar.
    app._right_open = False
    app._open_usage(rid)
    app._tick()
    assert app._dialog_kind is None
    assert app._right_open is False
    toasts = [dialog for dialog in page.dialogs if isinstance(dialog, ft.SnackBar)]
    assert any(
        "尚无调用记录" in text
        for dialog in toasts
        for text in walk_texts(dialog.content)
    )

    # Shield opens the inbox on its decisions filter.
    cast(Any, wb.approvals_button.on_click)(None)
    assert controller.inbox_open is True
    assert controller.inbox_filter == "decision"
    controller.close_inbox()
    app._tick()

    # Empty-state badges insert the completion trigger and open the palette.
    wb._insert_trigger("@")
    assert wb.editor.value == "@"
    assert wb._completion_mode == "file"
    assert wb._completion and wb._completion[0][0] == "shot.png"
    wb.editor.value = ""
    wb._editor_changed()
    wb._insert_trigger("/")
    assert wb.editor.value == "/"
    assert wb._completion_mode == "command"

    # The attach button opens an in-app picker instead of relying on zenity.
    wb.editor.value = ""
    wb._editor_changed()
    cast(Any, wb.attach_button.on_click)(None)
    assert app._dialog_kind == "image"
    assert app._image_field is not None
    app._image_field.value = "shot.png"
    app._submit_image_picker()
    app._tick()
    assert app._dialog_kind is None
    assert len(wb._pending_paths) == 1
    assert wb._pending_paths[0].endswith("shot.png")

    # Invalid paths stay in the dialog with a visible error.
    cast(Any, wb.attach_button.on_click)(None)
    assert app._image_field is not None
    app._image_field.value = "missing.png"
    app._submit_image_picker()
    assert app._dialog_kind == "image"
    assert app._image_error is not None
    assert "no such file" in app._image_error.value
    app._dismiss_dialog()

    # Usage is projected from a SessionUsage resource: the ring consumes its
    # status views and the tooltip lists the projected segment values.
    usage = _resource(
        "SessionUsage",
        "usage",
        namespace="sess-1",
        status={
            "session": "sess-1",
            "input_tokens": 1500,
            "output_tokens": 500,
            "last_input_tokens": 1500,
            "peak_input_tokens": 1500,
            "context_window": 10000,
            "headroom": 8500,
            "calls": 1,
        },
    )
    _host.ports[0].push_resource("added", usage)
    app._tick()
    tip = wb.usage_button.tooltip
    assert isinstance(tip, ft.Tooltip)
    assert "上下文用量 · 15%" in tip.message
    assert "ctx 1500/10000" in tip.message
    assert "tok 1500/500" in tip.message
    assert abs(float(wb._usage_ring.value or 0.0) - 0.15) < 0.001
    assert wb._usage_dot.bgcolor != ft.Colors.TRANSPARENT


@pytest.mark.anyio
async def test_approval_resource_locks_composer_shows_inbox_and_sends_intents(tmp_path):
    app, _page, controller, host, _modes = await build_app(tmp_path)
    rid = controller.runtime_order[0]
    port = host.ports[0]
    view = controller.views[rid]
    controller.open_workbench(rid)
    app._tick()
    workbench = app._workbench(rid)
    assert workbench.editor.disabled is False
    assert workbench._bar_box.visible is False

    # A pending Approval projects its bar view: composer locks and the bar shows
    # the projected question with key hints from the GUI keymap.
    approval = _approval_resource()
    port.push_resource("added", approval)
    app._tick()
    assert workbench.editor.disabled is True
    assert workbench._bar_box.visible is True
    bar_texts = walk_texts(workbench._bar_box)
    assert any("pytest -q tests/test_parser.py" in text for text in bar_texts)
    assert any("allow (y)" in text for text in bar_texts)
    assert any("deny (n)" in text for text in bar_texts)
    assert any("always (a)" in text for text in bar_texts)

    items = controller.inbox_views()
    assert len(items) == 1
    item = items[0]
    assert item.kind == _definition("Approval").type
    assert item.view.data["category"] == "decision"
    assert controller.inbox_counts() == {"decision": 1, "done": 0, "failed": 0}

    # The Inspector aggregates the Approval's inspector detail view.
    app._tick()
    inspector_texts = walk_texts(app._context_container.content)
    assert any("run_command" in text for text in inspector_texts)
    assert any("Approval" in text for text in inspector_texts)
    assert any("/w" in text for text in inspector_texts)

    # Inbox detail renders the projected actions with their key hints.
    controller.open_inbox_detail(controller.inbox_item_id(item))
    app._tick()
    inbox_texts = walk_texts(app._context_container.content)
    assert any("allow (y)" in text for text in inbox_texts)
    assert any("deny (n)" in text for text in inbox_texts)
    assert any("always (a)" in text for text in inbox_texts)
    assert any("在会话中打开" in text for text in inbox_texts)

    # Keyboard y submits the matching bar action as a ResourceIntent.
    controller.open_workbench(rid)
    app._tick()
    app._on_keyboard(key("y"))
    await anyio.sleep(0.01)
    app._tick()
    sent = port.intents[-1]
    assert sent.op == "action"
    assert sent.kind == _definition("Approval").type
    assert sent.action == "allow"
    assert sent.namespace == "sess-1"
    assert sent.name == "a1"

    # A decided Approval drops its pending bar/inbox views; the input unlocks.
    decided = _approval_resource(decision="allowed", version=2)
    port.push_resource("modified", decided)
    app._tick()
    assert workbench.editor.disabled is False
    assert workbench._bar_box.visible is False
    assert controller.inbox_views() == ()
    assert controller.inbox_counts() == {"decision": 0, "done": 0, "failed": 0}


@pytest.mark.anyio
async def test_launch_model_is_passed_to_host_without_slash_command(tmp_path):
    _app, _page, _controller, host, _modes = await build_app(
        tmp_path, launch={"model": "local/fast", "ephemeral": True}
    )
    assert host.model_overrides == ["local/fast"]
    assert host.ephemeral_flags == [True]
    port = host.ports[0]
    assert not any(line.startswith("/model") for line in port.sent)


@pytest.mark.anyio
async def test_approval_actions_send_deny_and_always_intents(tmp_path):
    approval = _approval_resource()
    _app, _page, controller, host, _modes = await build_app(
        tmp_path, resources=(approval,)
    )
    rid = controller.runtime_order[0]
    port = host.ports[0]
    bar = controller.bar_views(rid)[0]
    actions = {action["name"]: action for action in bar.view.data["actions"]}
    controller.trigger_action(rid, bar, actions["deny"])
    await anyio.sleep(0.01)
    assert port.intents[-1].action == "deny"
    controller.trigger_action(rid, bar, actions["always"])
    await anyio.sleep(0.01)
    assert port.intents[-1].action == "always"
    # Refusals come back as readable errors and do not change the resource.
    port.on_intent = lambda intent: IntentReply(
        request_id=intent.request_id, ok=False, error="approval is already allowed"
    )
    reply = await controller.submit_action(
        rid,
        kind=_definition("Approval").type,
        action="allow",
        namespace="sess-1",
        name="a1",
    )
    assert not reply.ok
    assert "already allowed" in controller.toasts[-1]
    assert controller.bar_views(rid)


@pytest.mark.anyio
async def test_model_overlay_opens_inline_menu_and_selects_through_form(tmp_path):
    session = _session_resource(
        "sess-1", title="chat", model="glm/glm-5.3", namespace="runtime-1"
    )
    glm = _model_resource(
        "glm/glm-5.3", label="glm / glm-5.3", namespace="runtime-1"
    )
    other = _model_resource("other/fast", label="other / fast", namespace="runtime-1")
    app, page, controller, host, _modes = await build_app(
        tmp_path, resources=(session, glm, other)
    )
    rid = controller.runtime_order[0]
    port = host.ports[0]
    view = controller.views[rid]
    app._tick()
    assert not hasattr(app, "_model_button")
    assert not any("模型设置" in text for text in walk_texts(app._sidebar_container.content))
    workbench = app._workbench(rid)
    assert not hasattr(workbench, "model_button")
    assert "glm / glm-5.3" in workbench._model_selector_text.value

    # The picker opens the Model overlay list as an inline menu, not a dialog.
    app.open_model_picker()
    app._tick()
    assert all(not isinstance(dialog, ft.AlertDialog) for dialog in page.dialogs)
    assert workbench._overlay_menu_box.visible is True
    composer_controls = cast(Any, workbench._composer.content).controls
    assert workbench._overlay_menu_box in composer_controls
    assert workbench.editor.visible is False
    menu = cast(Any, workbench._overlay_menu_box.content)
    menu_texts = walk_texts(menu)
    assert any("models" in text for text in menu_texts)
    assert any("glm / glm-5.3" in text for text in menu_texts)
    assert any("other / fast" in text for text in menu_texts)

    # A row action with an input schema opens a generic form dialog.
    rows = [
        control
        for control in walk_controls(menu)
        if getattr(control, "on_click", None) is not None
        and any("other / fast" in text for text in walk_texts(control))
    ]
    assert rows
    rows[0].on_click(None)
    app._tick()
    assert app._dialog_kind == "overlay"
    assert app._form_fields is not None and "session" in app._form_fields
    assert view.state.overlay is not None
    assert view.state.overlay.view.component == "form"
    cast(Any, app._form_fields["session"]).value = "sess-1"
    app._submit_form()
    await anyio.sleep(0.01)
    app._tick()
    sent = port.intents[-1]
    assert sent.op == "action"
    assert sent.kind == _definition("Model").type
    assert sent.action == "select"
    assert sent.name == "other/fast"
    assert sent.args == {"session": "sess-1"}
    assert view.state.overlay is None

    # The session resource drives the projected current model label.
    updated = _session_resource(
        "sess-1", title="chat", model="other/fast", namespace="runtime-1", version=2
    )
    port.push_resource("modified", updated)
    app._tick()
    assert "other / fast" in app._status_text.value
    assert "other / fast" in workbench._model_selector_text.value

    # The selector toggles the same inline overlay without any dialog.
    cast(Any, workbench.model_selector).on_click(None)
    app._tick()
    assert workbench._overlay_menu_box.visible is True
    cast(Any, workbench.model_selector).on_click(None)
    app._tick()
    assert workbench._overlay_menu_box.visible is False
    assert view.state.overlay is None
    assert all(isinstance(dialog, ft.SnackBar) for dialog in page.dialogs)

    # Closing the only tab leaves no conversation; the picker reports a toast.
    controller.close_tab(rid)
    app._tick()
    before = len(port.intents)
    app.open_model_picker()
    app._tick()
    assert len(port.intents) == before
    toasts = [dialog for dialog in page.dialogs if isinstance(dialog, ft.SnackBar)]
    assert any(
        "open a conversation before choosing its model" in text
        for dialog in toasts
        for text in walk_texts(dialog.content)
    )
    controller.open_workbench(rid)
    app._tick()

    # The more menu still exposes the model settings entry.
    more = app._show_more()
    assert more is not None and more.items
    labels = [cast(Any, item.content).value for item in more.items]
    assert "模型设置" in labels


# -- panels -------------------------------------------------------------------


@pytest.mark.anyio
async def test_generic_overlay_form_detail_viewref_and_runtime_intents(tmp_path):
    session = _session_resource("sess-1", title="chat", namespace="runtime-1")
    model = _model_resource("local/fast", namespace="runtime-1")
    approval = _approval_resource()
    app, page, controller, host, _modes = await build_app(
        tmp_path, resources=(session, model, approval)
    )
    rid = controller.runtime_order[0]
    port = host.ports[0]
    view = controller.views[rid]
    controller.open_workbench(rid)
    app._tick()
    workbench = app._workbench(rid)

    # Opening the Model overlay draws its list view inline as a composer menu.
    controller.open_kind_surface(rid, "Model")
    app._tick()
    overlay = view.state.overlay
    assert overlay is not None and overlay.view.component == "list"
    assert workbench._overlay_menu_box.visible is True
    assert page.dialogs == []

    # A row action with an input schema opens a generic form dialog.
    row = overlay.view.data["rows"][0]
    controller.trigger_action(
        rid,
        overlay,
        overlay.view.data["row_action"],
        namespace=str(row["namespace"]),
        name=str(row["name"]),
    )
    app._tick()
    assert app._dialog_kind == "overlay"
    assert app._form_fields is not None and "session" in app._form_fields
    assert view.state.overlay is not None
    assert view.state.overlay.view.component == "form"
    cast(Any, app._form_fields["session"]).value = "sess-1"
    app._submit_form()
    await anyio.sleep(0.01)
    app._tick()
    sent = port.intents[-1]
    assert (sent.op, sent.action, sent.name) == ("action", "select", "local/fast")
    assert sent.kind == _definition("Model").type
    assert sent.args == {"session": "sess-1"}
    assert view.state.overlay is None
    assert app._dialog_kind is None

    # A rejected form re-renders in place with its error and draft values.
    port.on_intent = lambda intent: IntentReply(
        request_id=intent.request_id, ok=False, error="field session: required"
    )
    controller.open_kind_surface(rid, "Model")
    app._tick()
    overlay = view.state.overlay
    assert overlay is not None
    row = overlay.view.data["rows"][0]
    controller.trigger_action(
        rid,
        overlay,
        overlay.view.data["row_action"],
        namespace=str(row["namespace"]),
        name=str(row["name"]),
    )
    app._tick()
    assert app._form_fields is not None
    cast(Any, app._form_fields["session"]).value = "draft-session"
    app._submit_form()
    await anyio.sleep(0.01)
    app._tick()
    assert view.state.overlay is not None
    assert view.state.overlay.view.component == "form"
    assert "field session: required" in view.state.form_error
    assert view.state.form_values["session"] == "draft-session"
    assert app._dialog_open is True
    assert any(
        "field session: required" in text
        for text in walk_texts(page.dialogs[-1].content)
    )
    assert app._form_fields is not None
    assert app._form_fields["session"].value == "draft-session"

    # A successful reply carrying a domain result closes the form and shows
    # the UI's own presentation of that result.
    port.on_intent = lambda intent: IntentReply(
        request_id=intent.request_id,
        ok=True,
        result=CommandResult(level="info", text="saved"),
    )
    app._submit_form()
    await anyio.sleep(0.01)
    app._tick()
    assert view.state.overlay is None
    assert app._dialog_open is False
    toasts = [dialog for dialog in page.dialogs if isinstance(dialog, ft.SnackBar)]
    assert any("saved" in text for dialog in toasts for text in walk_texts(dialog.content))

    # A detail view opened locally from the UI's own projected views renders
    # in a generic info dialog.
    inspector = next(
        item
        for item in controller.kernel.views(
            runtime=rid, kind=_definition("Approval").type
        )
        if item.view.component == "detail"
    )
    controller.open_overlay(rid, inspector)
    app._tick()
    assert app._dialog_kind == "overlay"
    assert any(
        "run_command" in text for text in walk_texts(page.dialogs[-1].content)
    )
    app._close_overlay_dialog()
    app._tick()
    assert view.state.overlay is None
    assert app._dialog_open is False

    # A second runtime routes intents through its own port, never the first.
    second = await controller.create_runtime(new=True)
    rid2 = second.ref.runtime
    port2 = host.ports[1]
    assert rid2 != rid
    before = len(port.intents)
    controller.open_kind_surface(rid2, "Model")
    app._tick()
    overlay2 = controller.views[rid2].state.overlay
    assert overlay2 is not None
    row2 = overlay2.view.data["rows"][0]
    controller.trigger_action(
        rid2,
        overlay2,
        overlay2.view.data["row_action"],
        namespace=str(row2["namespace"]),
        name=str(row2["name"]),
    )
    app._tick()
    overlay2_state = controller.views[rid2].state.overlay
    assert overlay2_state is not None
    assert overlay2_state.view.component == "form"
    fields2 = app._form_fields
    assert fields2 is not None
    cast(Any, fields2["session"]).value = "sess-2"
    app._submit_form()
    await anyio.sleep(0.01)
    app._tick()
    assert port2.intents[-1].action == "select"
    assert len(port.intents) == before


# -- projects, tabs ------------------------------------------------------------


@pytest.mark.anyio
async def test_sidebar_lists_projects_and_sessions_and_reopens_hidden_tabs(tmp_path):
    root = tmp_path / "first"
    root.mkdir()
    second = tmp_path / "second"
    second.mkdir()
    app, _page, controller, _host, _modes = await build_app(root)
    rid1 = controller.runtime_order[0]
    controller.add_project(second)
    rid2 = await controller.new_session()
    await anyio.sleep(0.01)
    app._tick()
    assert rid2 is not None
    texts = walk_texts(app._sidebar_container.content)
    assert any(root.name in text for text in texts)
    assert any(second.name in text for text in texts)
    assert any("新会话" in text for text in texts)

    controller.close_tab(rid2)
    app._tick()
    assert rid2 in controller.hidden_runtimes
    sidebar_texts = walk_texts(app._sidebar_container.content)
    assert any("新会话" in text for text in sidebar_texts)
    controller.open_workbench(rid2)
    app._tick()
    assert rid2 not in controller.hidden_runtimes
    assert controller.active_runtime == rid2
    assert controller.active_conversation() == rid2

    controller.open_workbench(rid1)
    app._tick()
    assert controller.active_runtime == rid1


@pytest.mark.anyio
async def test_project_dialog_and_session_tabs_manage_sessions_without_cockpit(tmp_path):
    root = tmp_path / "first"
    root.mkdir()
    second = tmp_path / "second"
    second.mkdir()
    app, _page, controller, host, _modes = await build_app(root)
    rid = controller.runtime_order[0]
    assert controller.summary(rid).state == "idle"
    assert controller.inbox_views() == ()

    app._open_add_project()
    assert app._add_project_field is not None
    nested = second / "nested"
    nested.mkdir()
    app._add_project_field.value = str(second)
    app._show_add_project_browser()
    assert app._add_project_browser is not None
    assert app._add_project_browser.visible is True
    assert app._add_project_browse_dir == second.resolve()
    assert app._add_project_browser_path is not None
    assert app._add_project_browser_path.value == str(second.resolve())
    assert any(
        "nested" in text for text in walk_texts(app._add_project_browser)
    )
    app._load_add_project_dir(nested)
    assert app._add_project_field.value == str(nested.resolve())
    app._add_project_browse_up()
    assert app._add_project_browse_dir == second.resolve()
    assert app._add_project_field.value == str(second.resolve())
    app._add_project_field.value = str(second)
    app._submit_add_project()
    app._tick()
    entry = controller.registry.get(str(second))
    assert entry is not None
    assert controller.summaries_for_project(entry.key) == []
    assert app._dialog_open is False

    # Opening a project creates its own runtime tab and makes it active.
    await controller.open_project_workbench(entry.key)
    await anyio.sleep(0.01)
    app._tick()
    assert len(controller.runtime_order) == 2
    rid2 = controller.runtime_order[1]
    assert controller.active_runtime == rid2
    project2 = controller.project_for(rid2)
    assert project2 is not None and project2.key == entry.key

    # New session for the same project opens another tab beside it.
    await controller.new_session_for_project(entry.key)
    await anyio.sleep(0.01)
    app._tick()
    assert len(controller.runtime_order) == 3
    rid3 = controller.runtime_order[2]
    assert controller.active_runtime == rid3
    assert host.ports[2].sent == [] or "/new" not in host.ports[2].sent

    # Invalid add project is reported and not registered.
    assert app.add_project(tmp_path / "missing") is False
    assert controller.registry.get(str(tmp_path / "missing")) is None

    # Opening the first session tab switches the workspace back to it.
    controller.open_workbench(rid)
    app._tick()
    assert controller.active_runtime == rid
    assert any("first" in text for text in walk_texts(app._center_body.content) if text)
    # Closing the active tab focuses another visible tab; no cockpit fallback.
    controller.close_tab(rid)
    app._tick()
    assert controller.active_runtime in (rid2, rid3)
    assert any("新会话" in text or "会话" in text for text in walk_texts(app._tabs_box.content))


@pytest.mark.anyio
async def test_multi_runtime_tabs_preserve_drafts_and_detach_without_closing(tmp_path):
    app, _page, controller, host, _modes = await build_app(tmp_path)
    rid1 = controller.runtime_order[0]
    second = await controller.create_runtime(new=True)
    rid2 = second.ref.runtime
    controller.open_workbench(rid1)
    app._tick()
    wb1 = app._workbench(rid1)
    wb1.editor.value = "draft one"
    wb1._editor_changed()
    app._tick()
    controller.open_workbench(rid2)
    app._tick()
    wb2 = app._workbench(rid2)
    wb2.editor.value = "draft two"
    wb2._editor_changed()
    app._tick()
    assert controller.views[rid1].state.draft == "draft one"
    assert controller.views[rid2].state.draft == "draft two"
    controller.open_workbench(rid1)
    app._tick()
    assert wb1.editor.value == "draft one"
    assert app._tabs_box.visible is True
    tabs_texts = walk_texts(app._tabs_box)
    assert any(text.count("draft") == 0 for text in tabs_texts)
    assert len(controller.visible_runtimes()) == 2
    controller.close_tab(rid1)
    assert rid1 in controller.hidden_runtimes
    assert host.ports[0].closed is False
    assert controller.active_runtime == rid2
    assert controller.visible_runtimes() == [rid2]


# -- palette, composer, keyboard, history, theme -------------------------------


@pytest.mark.anyio
async def test_command_palette_searches_navigates_and_activates(tmp_path):
    commands = (
        _resource(
            "Command",
            "model",
            namespace="runtime-1",
            spec={"name": "model", "summary": "switch the model", "source": "runtime"},
        ),
        _resource(
            "Command",
            "new",
            namespace="runtime-1",
            spec={"name": "new", "summary": "start a fresh session", "source": "runtime"},
        ),
    )
    app, page, controller, host, _modes = await build_app(
        tmp_path, resources=commands
    )
    rid = controller.runtime_order[0]
    port = host.ports[0]
    app._on_keyboard(key("k", ctrl=True))
    assert app.palette_open is True
    assert page.dialogs
    items = palette_items(controller, "")
    assert any(item.label == "/model" for item in items)
    assert any(item.kind == "project" for item in items)
    assert any(item.kind == "session" for item in items)

    app._palette_set_query("mod")
    filtered = app._palette_items()
    assert [item.label for item in filtered] == ["/model"]
    app._on_keyboard(key("enter"))
    await anyio.sleep(0.01)
    app._tick()
    assert app.palette_open is False
    palette_overlay = controller.views[rid].state.overlay
    assert palette_overlay is not None
    assert palette_overlay.view.kind == _definition("Model").type

    # Up/down navigation moves the selected row and Esc closes.
    app._on_keyboard(key("k", ctrl=True))
    app._palette_set_query("")
    before = app.palette_index
    app._on_keyboard(key("ArrowDown"))
    assert app.palette_index == before + 1
    app._on_keyboard(key("ArrowUp"))
    assert app.palette_index == before
    app._on_keyboard(key("Escape"))
    assert app.palette_open is False

    # Activating a session palette item opens its workbench.
    app.open_palette("当前会话")
    items = app._palette_items()
    session_index = next(i for i, item in enumerate(items) if item.kind == "session")
    app._palette_activate(session_index)
    await anyio.sleep(0.01)
    assert controller.active_runtime == rid

    # Activating /new opens a fresh runtime tab instead of replacing the current session.
    app.open_palette("new")
    items = app._palette_items()
    command_index = next(i for i, item in enumerate(items) if item.key == "command:new")
    app._palette_activate(command_index)
    await anyio.sleep(0.01)
    assert len(controller.runtime_order) == 2
    assert controller.active_runtime != rid
    assert port.sent == [], "the existing session is not replaced in place"


@pytest.mark.anyio
async def test_new_session_opens_a_new_tab_while_the_old_session_stays_open(tmp_path):
    app, _page, controller, host, _modes = await build_app(tmp_path)
    rid1 = controller.runtime_order[0]
    controller.open_workbench(rid1)
    app._tick()
    wb1 = app._workbench(rid1)
    wb1.editor.value = "keep this draft"
    wb1._editor_changed()
    app._tick()

    rid2 = await controller.new_session()
    await anyio.sleep(0.01)
    app._tick()
    assert rid2 is not None and rid2 != rid1
    assert controller.runtime_order == [rid1, rid2]
    assert controller.active_runtime == rid2
    assert host.ports[0].sent == [], "the old runtime was not asked to switch sessions"
    assert controller.views[rid1].state.draft == "keep this draft"
    assert len(controller.visible_runtimes()) == 2
    assert app._tabs_box.visible is True

    controller.open_workbench(rid1)
    app._tick()
    assert app._workbench(rid1).editor.value == "keep this draft"
    wb = app._workbench(rid1)
    wb.editor.value = "/new"
    wb._editor_changed()
    wb.submit()
    await anyio.sleep(0.01)
    assert len(controller.runtime_order) == 3
    assert controller.active_runtime != rid1
    assert host.ports[0].sent == []

    # `/sessions new` from the composer also opens a tab.
    controller.open_workbench(rid1)
    wb = app._workbench(rid1)
    wb.editor.value = "/sessions new"
    wb._editor_changed()
    wb.submit()
    await anyio.sleep(0.01)
    assert len(controller.runtime_order) == 4
    assert host.ports[0].sent == []


@pytest.mark.anyio
async def test_sessions_overlay_rows_and_kind_action_send_intents(tmp_path):
    sessions = (
        _session_resource("sess-1", title="first", namespace="runtime-1"),
        _session_resource("sess-abc", title="older", namespace="runtime-1"),
    )
    _app, _page, controller, host, _modes = await build_app(
        tmp_path, resources=sessions
    )
    rid1 = controller.runtime_order[0]
    port = host.ports[0]
    view = controller.views[rid1]
    controller.open_workbench(rid1)
    controller.open_kind_surface(rid1, "Session")
    overlay = view.state.overlay
    assert overlay is not None and overlay.view.component == "list"
    data = overlay.view.data
    assert [row["name"] for row in data["rows"]] == ["sess-1", "sess-abc"]

    older = next(row for row in data["rows"] if row["name"] == "sess-abc")
    controller.trigger_action(
        rid1,
        overlay,
        data["row_action"],
        namespace=str(older["namespace"]),
        name=str(older["name"]),
    )
    await anyio.sleep(0.01)
    sent = port.intents[-1]
    assert sent.op == "action"
    assert sent.kind == _definition("Session").type
    assert sent.action == "open"
    assert sent.name == "sess-abc"
    assert sent.namespace == "runtime-1"

    kind_action = next(
        action for action in data["kind_actions"] if action["name"] == "new"
    )
    controller.trigger_action(rid1, overlay, kind_action, kind_level=True)
    await anyio.sleep(0.01)
    sent = port.intents[-1]
    assert sent.action == "new"
    assert sent.kind == _definition("Session").type
    assert sent.name == ""
    assert sent.namespace == ""


@pytest.mark.anyio
async def test_composer_submit_slash_completion_and_history(tmp_path):
    commands = (
        _resource(
            "Command",
            "model",
            namespace="runtime-1",
            spec={"name": "model", "summary": "switch the model", "source": "runtime"},
        ),
        _resource(
            "Command",
            "new",
            namespace="runtime-1",
            spec={"name": "new", "summary": "start a fresh session", "source": "runtime"},
        ),
        _resource(
            "Command",
            "tools",
            namespace="runtime-1",
            spec={"name": "tools", "summary": "list the toolset the model may call", "source": "plugin"},
        ),
    )
    app, page, controller, host, _modes = await build_app(
        tmp_path, resources=commands
    )
    rid = controller.runtime_order[0]
    port = host.ports[0]
    view = controller.views[rid]
    controller.open_workbench(rid)
    app._tick()
    wb = app._workbench(rid)
    wb.editor.value = "hi"
    wb._editor_changed()
    wb.submit()
    await anyio.sleep(0.01)
    app._tick()
    assert port.sent == ["hi"]
    assert wb.editor.value == ""
    assert isinstance(view.state.blocks[-1], UserBlock)
    assert view.state.blocks[-1].text == "hi"
    assert view.state.title == "hi"

    wb.editor.value = "/mo"
    wb._editor_changed()
    assert wb._completion and wb._completion[0][0] == "model"
    wb.submit()  # enter accepts the completion into the editor
    assert wb.editor.value == "/model "
    assert port.sent == ["hi"]

    wb.editor.value = "/model"
    wb._editor_changed()
    wb.submit()
    await anyio.sleep(0.01)
    app._tick()
    assert view.state.overlay is not None
    assert view.state.overlay.view.kind == _definition("Model").type
    assert wb._overlay_menu_box.visible is True

    # A fully typed command runs on the first Enter instead of accepting a
    # completion that only adds a trailing space; it routes through the
    # Command resource's invoke action, not a raw driver line.
    wb.editor.value = "/tools"
    wb._editor_changed()
    assert wb._completion and wb._completion[0][0] == "tools"
    wb.submit()
    await anyio.sleep(0.01)
    app._tick()
    sent = port.intents[-1]
    assert sent.op == "action"
    assert sent.kind == _definition("Command").type
    assert sent.action == "invoke"
    assert sent.name == "tools"
    assert sent.args == {"arguments": ""}
    assert wb.editor.value == ""

    # History navigation restores the draft with the GUI defaults.
    wb.editor.value = "draft"
    wb._editor_changed()
    app._on_keyboard(key("p", ctrl=True))
    assert wb.editor.value == "/tools"
    app._on_keyboard(key("n", alt=True))
    assert wb.editor.value == "draft"

    # Escape cancels a running turn.
    view.turn_started()
    app._tick()
    app._on_keyboard(key("Escape"))
    assert port.cancel_count == 1
    view.turn_finished()

    # Ctrl+U pops the context usage tip projected from SessionUsage status
    # views, without opening the right sidebar.
    usage = _resource(
        "SessionUsage",
        "usage",
        namespace="sess-1",
        status={
            "session": "sess-1",
            "input_tokens": 1500,
            "output_tokens": 500,
            "last_input_tokens": 1500,
            "peak_input_tokens": 1500,
            "context_window": 10000,
            "headroom": 8500,
            "calls": 1,
        },
    )
    port.push_resource("added", usage)
    app._tick()
    app._right_open = False
    app._on_keyboard(key("u", ctrl=True))
    app._tick()
    assert app._dialog_kind is None
    assert app._right_open is False
    toasts = [dialog for dialog in page.dialogs if isinstance(dialog, ft.SnackBar)]
    assert any(
        "上下文用量 · 15%" in text
        for dialog in toasts
        for text in walk_texts(dialog.content)
    )


@pytest.mark.anyio
async def test_composer_at_mention_completes_project_files(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    (root / "notes.txt").write_text("hello", encoding="utf-8")
    (root / "shot.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
    app, _page, controller, host, _modes = await build_app(root)
    rid = controller.runtime_order[0]
    controller.open_workbench(rid)
    app._tick()
    wb = app._workbench(rid)

    wb.editor.value = "check @no"
    wb._editor_changed()
    assert wb._completion_mode == "file"
    assert wb._completion and wb._completion[0][0] == "notes.txt"
    wb._accept_completion()
    assert wb.editor.value == "check notes.txt "
    assert wb._completion == []

    wb.editor.value = "@sh"
    wb._editor_changed()
    assert wb._completion_mode == "file"
    assert wb._completion and wb._completion[0][0] == "shot.png"
    wb._accept_completion()
    assert wb.editor.value.startswith("@")
    assert wb.editor.value.endswith("shot.png ")
    assert str(root) in wb.editor.value
    assert any(Path(path).name == "shot.png" for path in wb._attachment_paths())

    wb.editor.value = "look at @no"
    wb._editor_changed()
    wb._accept_completion()
    wb.submit()
    await anyio.sleep(0.01)
    assert host.ports[0].sent[-1].strip() == "look at notes.txt"


@pytest.mark.anyio
async def test_attachment_parse_failure_is_reported_and_images_render_in_user_block(tmp_path):
    app, _page, controller, host, _modes = await build_app(tmp_path)
    rid = controller.runtime_order[0]
    controller.open_workbench(rid)
    app._tick()
    wb = app._workbench(rid)
    wb.editor.value = "@/no/such/image.png"
    wb._editor_changed()
    wb.submit()
    await anyio.sleep(0.01)
    view = controller.views[rid]
    assert wb.editor.value == "@/no/such/image.png"
    assert host.ports[0].sent == []
    assert any("no such file" in getattr(block, "text", "") for block in view.state.blocks)
    wb.editor.value = ""
    wb._editor_changed()
    image = ImagePart(name="shot.png", data="abc", media_type="image/png")
    view.show_user_now("look", (image,))
    app._tick()
    last = view.state.blocks[-1]
    assert isinstance(last, UserBlock)
    assert last.images and last.images[0].name == "shot.png"
    assert host.ports[0].sent == []


@pytest.mark.anyio
async def test_composer_gallery_previews_removes_and_submits_images(tmp_path):
    import base64

    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Y9Zl7sAAAAASUVORK5CYII="
    )
    shot = tmp_path / "shot.png"
    shot.write_bytes(png)
    app, _page, controller, host, _modes = await build_app(tmp_path)
    rid = controller.runtime_order[0]
    controller.open_workbench(rid)
    app._tick()
    wb = app._workbench(rid)
    assert wb.send_button.width == 32
    assert wb.model_selector.on_click is not None

    wb._pending_paths.append(str(shot))
    wb.editor.value = "看看这张图"
    wb._editor_changed()
    app._tick()
    assert wb._attachment_row.visible is True
    assert any("#1" in text for text in walk_texts(wb._attachment_row))
    assert any("图片 #1" in text for text in walk_texts(wb._attachment_caption_row))
    assert wb.editor.value == "看看这张图"

    wb._remove_attachment(0)
    app._tick()
    assert wb._pending_paths == []
    assert wb._attachment_row.visible is False
    assert wb._attachment_caption_row.visible is False

    wb._pending_paths.append(str(shot))
    wb._editor_changed()
    wb.submit()
    await anyio.sleep(0.01)
    app._tick()
    assert wb._pending_paths == []
    assert wb._attachment_row.visible is False
    view = controller.views[rid]
    last = view.state.blocks[-1]
    assert isinstance(last, UserBlock)
    assert last.images and last.images[0].name == "shot.png"
    assert host.ports[0].sent and "看看这张图" in host.ports[0].sent[-1]


@pytest.mark.anyio
async def test_theme_toggle_persists_preference_and_updates_tokens(tmp_path):
    from coco.agent import state

    app, page, _controller, _host, _modes = await build_app(
        tmp_path,
        config=GuiConfig(theme="dark"),
    )
    menu = app._show_more()
    assert menu is not None
    assert menu.bgcolor == app.tokens.bg_raised
    assert menu.elevation == 0
    labels = [cast(Any, item.content).value for item in menu.items]
    assert "profiles" in labels and "toggle theme" in labels
    theme_item = next(
        item for item in menu.items if cast(Any, item.content).value == "toggle theme"
    )
    assert theme_item.on_click is not None
    cast(Any, theme_item.on_click)(None)
    assert state.read_gui()["theme"] == "light"
    assert page.theme_mode is not None and page.theme_mode.name == "LIGHT"
    assert app.tokens.bg_base == theme.LIGHT.bg_base
    assert not page.dialogs

    menu = app._show_more()
    assert menu is not None
    assert menu.bgcolor == app.tokens.bg_raised
    second_item = next(
        item for item in menu.items if cast(Any, item.content).value == "toggle theme"
    )
    assert second_item.on_click is not None
    cast(Any, second_item.on_click)(None)
    assert state.read_gui()["theme"] == "dark"
    assert app.tokens.bg_base == theme.DARK.bg_base


def test_theme_system_mode_and_material_scheme_follow_tokens():
    page = FakePage()
    page.platform_brightness = SimpleNamespace(value="light")
    tokens = theme.apply_page(page, "system")
    assert tokens.mode == "light" and tokens.bg_base == theme.LIGHT.bg_base
    assert page.theme_mode is not None and page.theme_mode.name == "SYSTEM"
    assert page.theme is not None and page.theme.color_scheme.primary == theme.LIGHT.accent
    assert page.dark_theme is not None and page.dark_theme.color_scheme.primary == theme.DARK.accent
    assert page.dark_theme.color_scheme.surface == theme.DARK.bg_raised
    assert page.theme.popup_menu_theme is not None
    assert page.theme.popup_menu_theme.color == theme.LIGHT.bg_raised
    assert page.dark_theme.popup_menu_theme is not None
    assert page.dark_theme.popup_menu_theme.color == theme.DARK.bg_raised

    page.platform_brightness = SimpleNamespace(value="dark")
    tokens = theme.apply_page(page, "system")
    assert tokens.mode == "dark" and page.bgcolor == theme.DARK.bg_base


# -- lifecycle / modes --------------------------------------------------------


@pytest.mark.anyio
async def test_shutdown_closes_host_ports_and_window_cleanly(tmp_path):
    app, page, controller, host, _modes = await build_app(tmp_path)
    await app._shutdown()
    assert controller.closed is True
    assert host.closed is True
    assert all(port.closed for port in host.ports)
    assert page.window.destroyed is True
    assert app._closed is True
    # Idempotent second shutdown does nothing harmful.
    await app._shutdown()
    assert page.window.destroyed is True


@pytest.mark.anyio
async def test_process_mode_selection_uses_host_factory_and_cleanup(tmp_path):
    app, _page, controller, host, modes = await build_app(
        tmp_path,
        launch_mode="process",
    )
    assert modes == ["process"]
    assert host.mode == "process"
    assert controller.runtime_mode == "process"
    rid = controller.runtime_order[0]
    await controller.submit_prompt(rid, "hello")
    assert host.ports[0].sent == ["hello"]
    await app._shutdown()
    assert host.closed and host.ports[0].closed and controller.closed

    # gui.yaml runtime drives host selection when launch/runtime is unset.
    captured: list[str] = []

    def factory(mode: str, view_factory: Any) -> FakeHost:
        captured.append(mode)
        return FakeHost(mode, view_factory)

    config = GuiConfig(runtime="process")
    registry = ProjectRegistry.load(initial_root=tmp_path)
    controller2 = FrontController(
        config=config,
        registry=registry,
        launch=LaunchOptions(
            project=registry.first().to_ref(profile="agent"),
            profile="agent",
            runtime=config.runtime,
        ),
        host_factory=factory,
        dispatcher=Dispatcher(),
    )
    controller2.bind_loop(ImmediateLoop())
    assert controller2.runtime_mode == "process"
    await controller2.start()
    assert captured == ["process"]
    assert controller2.runtime_order == ["runtime-1"]
    await controller2.close()


@pytest.mark.anyio
async def test_boot_failure_sets_notice_and_closes_window(tmp_path):
    class FailingPort(FakePort):
        async def start(self) -> FrontSnapshot:
            raise RuntimeError("profile missing")

    class FailingHost(FakeHost):
        async def create(self, request: Any, **kwargs: Any) -> FakePort:
            port = FailingPort(
                RuntimeRef(runtime="runtime-1", project=request.project, profile="agent")
            )
            port._view = self._view_factory(port.ref, port)
            self.ports.append(port)
            return port

    registry = ProjectRegistry.load(initial_root=tmp_path, profile="agent")
    launch = LaunchOptions(project=registry.first().to_ref(profile="agent"), profile="agent")
    controller = FrontController(
        config=GuiConfig(theme="dark"),
        registry=registry,
        launch=launch,
        host_factory=lambda mode, vf: FailingHost(mode, vf),
        dispatcher=Dispatcher(),
    )
    controller.bind_loop(ImmediateLoop())
    page = FakePage()
    app = FletApp(page, controller, config=GuiConfig(theme="dark"))
    await app.mount()
    ok = await app.boot()
    await anyio.sleep(0.01)
    assert ok is False
    assert app.boot_error and "profile missing" in app.boot_error
    assert app._closed is True
    assert page.window.destroyed is True


@pytest.mark.anyio
async def test_workspace_snapshot_round_trip_filters_missing_and_malformed():
    workspace = Workspace()
    workspace.sync_sessions(["r1"], "r1", {"r1": "Chat"})
    workspace.open_file("/proj/a.py")
    workspace.open_file("/proj/b.py")
    code = workspace.code_pane()
    assert code is not None
    assert workspace.drop_tab("file:/proj/b.py", code.id, "top") is True
    root = workspace.root
    assert isinstance(root, SplitNode)
    vertical = next(
        child
        for child in root.children
        if isinstance(child, SplitNode)
    )
    assert workspace.adjust_split(vertical.id, 0, 0.2) is True
    snapshot = workspace.snapshot()

    restored = Workspace()
    dropped = restored.restore_snapshot(
        snapshot,
        available_sessions={"r1"},
        valid_file=lambda path: path == "/proj/a.py",
    )
    assert dropped == ["/proj/b.py"]
    assert restored.find("session", "r1") is not None
    assert found_pane(restored, "file", "/proj/a.py").tabs
    assert restored.find("file", "/proj/b.py") is None
    assert isinstance(restored.root, SplitNode)
    assert restored.root.axis == "horizontal"
    assert restored.root.ratios == pytest.approx(root.ratios)

    # Duplicate file tabs and stale session tabs are filtered; ratios normalize.
    malformed = {
        "root": {
            "type": "split",
            "axis": "vertical",
            "ratios": [2, 1],
            "children": [
                {
                    "type": "pane",
                    "id": "p1",
                    "kind": "mixed",
                    "tabs": [
                        {"kind": "file", "ref": "/proj/a.py"},
                        {"kind": "file", "ref": "/proj/a.py"},
                        {"kind": "session", "ref": "gone"},
                    ],
                },
                {"type": "pane", "id": "p2", "kind": "code"},
                "broken",
            ],
        }
    }
    target = Workspace()
    assert target.restore_snapshot(
        malformed,
        available_sessions={"r1"},
        valid_file=lambda path: path == "/proj/a.py",
    ) == []
    assert isinstance(target.root, Pane)
    assert [tab.ref for tab in target.root.tabs] == ["/proj/a.py"]

    # A snapshot with no restorable tabs leaves the existing workspace alone.
    before = target.snapshot()
    target.restore_snapshot(
        {"root": {"type": "pane", "id": "p", "tabs": [{"kind": "file", "ref": "/missing"}]}},
        available_sessions=set(),
        valid_file=lambda path: False,
    )
    assert target.snapshot() == before


@pytest.mark.anyio
async def test_workspace_layout_persists_and_restores_across_apps(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    source_a = root / "a.py"
    source_b = root / "b.py"
    source_c = root / "c.py"
    source_a.write_text("a = 1\n", encoding="utf-8")
    source_b.write_text("b = 2\n", encoding="utf-8")
    source_c.write_text("c = 3\n", encoding="utf-8")
    a_path = str(source_a.resolve())
    b_path = str(source_b.resolve())
    c_path = str(source_c.resolve())

    app, _page, controller, _host, _modes = await build_app(root)
    app._tick()
    app._open_file(a_path)
    app._tick()
    workspace = controller.workspace
    code = workspace.code_pane()
    assert code is not None
    assert app._drop_workspace_data(f"file:{b_path}", code.id, edge="bottom") is True
    app._tick()
    pane_b = found_pane(workspace, "file", b_path)
    assert app._drop_workspace_data(f"file:{c_path}", pane_b.id, edge="center") is True
    app._tick()
    assert isinstance(workspace.root, SplitNode)
    vertical = next(
        child
        for child in workspace.root.children
        if isinstance(child, SplitNode)
    )
    assert workspace.adjust_split(vertical.id, 0, 0.2) is True
    assert workspace.adjust_split(workspace.root.id, 0, 0.05) is True
    app._dock_panel("sidebar", "top")
    app._dock_panel("context", "bottom")
    app._panel_heights["sidebar"] = 260
    app._panel_heights["context"] = 210
    app._set_sidebar_mode("files")
    app._tick()
    app._persist_layout(force=True)
    saved_root_ratios = list(workspace.root.ratios)
    saved_vertical_ratios = list(vertical.ratios)

    # Remove one open file before a fresh app boots: its tab is dropped with a notice.
    source_b.unlink()
    app2, _page2, controller2, _host2, _modes2 = await build_app(root)
    app2._tick()
    assert app2._panel_sides == {"sidebar": "top", "context": "bottom"}
    assert app2._panel_heights["sidebar"] == 260
    assert app2._panel_heights["context"] == 210
    assert app2._sidebar_mode == "files"
    restored = controller2.workspace
    assert restored.find("session", controller2.runtime_order[0]) is not None
    assert restored.find("file", a_path) is not None
    assert restored.find("file", b_path) is None
    assert restored.find("file", c_path) is not None
    assert isinstance(restored.root, SplitNode)
    assert restored.root.axis == "horizontal"
    assert restored.root.ratios == pytest.approx(saved_root_ratios)
    restored_vertical = next(
        child
        for child in restored.root.children
        if isinstance(child, SplitNode)
    )
    assert restored_vertical.axis == "vertical"
    assert restored_vertical.ratios == pytest.approx(saved_vertical_ratios)
    toast_texts = [
        text
        for dialog in _page2.dialogs
        if isinstance(dialog, ft.SnackBar)
        for text in walk_texts(dialog.content)
    ]
    assert any("已移除不存在的文件标签" in text and "b.py" in text for text in toast_texts)


@pytest.mark.anyio
async def test_workspace_shortcuts_close_cycle_focus_and_split(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    source_a = root / "a.py"
    source_b = root / "b.py"
    source_a.write_text("a = 1\n", encoding="utf-8")
    source_b.write_text("b = 2\n", encoding="utf-8")
    a_path = str(source_a.resolve())
    b_path = str(source_b.resolve())
    app, _page, controller, _host, _modes = await build_app(root)
    app._tick()
    rid1 = controller.runtime_order[0]
    rid2 = await controller.new_session()
    await anyio.sleep(0.01)
    assert rid2 is not None
    controller.open_workbench(rid1)
    app._open_file(a_path)
    app._open_file(b_path)
    app._tick()
    workspace = controller.workspace
    code = workspace.code_pane()
    assert code is not None
    assert [tab.ref for tab in code.tabs] == [a_path, b_path]
    assert code.active_tab_id == f"file:{b_path}"

    # Ctrl+Shift+Tab / Ctrl+Tab cycle tabs inside the focused pane.
    app._on_keyboard(key("Tab", ctrl=True, shift=True))
    app._tick()
    assert code.active_tab_id == f"file:{a_path}"
    assert controller.active_file == a_path
    app._on_keyboard(key("Tab", ctrl=True))
    app._tick()
    assert code.active_tab_id == f"file:{b_path}"

    # Ctrl+Alt+Right / Left cycle workspace panes and restore focus.
    app._on_keyboard(key("ArrowRight", ctrl=True, alt=True))
    app._tick()
    focused = workspace.focused_pane()
    assert focused is not None and focused.kind == "session"
    app._on_keyboard(key("ArrowRight", ctrl=True, alt=True))
    app._tick()
    focused = workspace.focused_pane()
    assert focused is not None and focused.id == code.id
    app._on_keyboard(key("ArrowLeft", ctrl=True, alt=True))
    app._tick()
    focused = workspace.focused_pane()
    assert focused is not None and focused.kind == "session"
    app._on_keyboard(key("ArrowLeft", ctrl=True, alt=True))
    app._tick()
    assert workspace.focused_pane() is code

    # Ctrl+W closes the active file tab, then collapses the empty code pane.
    app._on_keyboard(key("w", ctrl=True))
    app._tick()
    assert [tab.ref for tab in code.tabs] == [a_path]
    assert controller.active_file == a_path
    app._on_keyboard(key("w", ctrl=True))
    app._tick()
    assert workspace.code_pane() is None
    assert controller.active_file is None
    focused = workspace.focused_pane()
    assert focused is not None and focused.kind == "session"

    # Closing the active session tab hides that runtime and activates another.
    controller.open_workbench(rid1)
    app._tick()
    app._on_keyboard(key("w", ctrl=True))
    app._tick()
    assert rid1 in controller.hidden_runtimes
    assert controller.active_runtime == rid2

    # Ctrl+Shift+S toggles splitting the active session tab right and back.
    controller.open_workbench(rid1)
    app._tick()
    app._on_keyboard(key("s", ctrl=True, shift=True))
    app._tick()
    assert app._split_runtime == rid2
    assert isinstance(workspace.root, SplitNode)
    app._on_keyboard(key("s", ctrl=True, shift=True))
    app._tick()
    assert app._split_runtime is None
    assert len(workspace.panes()) == 1


def test_workspace_model_drag_reorder_split_merge_and_resize():
    workspace = Workspace()
    workspace.sync_sessions(["r1", "r2"], "r1", {"r1": "Chat", "r2": "Other"})
    first, _ = workspace.open_file("/proj/a.py")
    second, _ = workspace.open_file("/proj/b.py")
    code = workspace.code_pane()
    session = workspace.session_pane()
    assert code is not None and session is not None
    assert [tab.ref for tab in code.tabs] == ["/proj/a.py", "/proj/b.py"]

    # Reorder within a pane: dropping a tab onto another tab's slot.
    moved = workspace.move_tab(first.id, code.id, 1, activate=False)
    assert moved is first
    assert [tab.ref for tab in code.tabs] == ["/proj/b.py", "/proj/a.py"]
    assert code.active_tab_id == second.id
    assert workspace.move_tab(second.id, code.id, 1, activate=False) is second
    assert [tab.ref for tab in code.tabs] == ["/proj/a.py", "/proj/b.py"]

    # Move a file tab to another pane's center and make it active there.
    assert workspace.drop_tab(second.id, session.id, "center") is True
    assert found_pane(workspace, "file", "/proj/b.py") is session
    assert workspace.active_file() == "/proj/b.py"

    # Drop a tab on an edge to split the target pane vertically.
    assert workspace.drop_tab(second.id, code.id, "top") is True
    assert isinstance(workspace.root, SplitNode)
    assert workspace.root.axis == "horizontal"
    vertical = next(
        child for child in workspace.root.children if isinstance(child, SplitNode)
    )
    assert vertical.axis == "vertical"
    pane_b = found_pane(workspace, "file", "/proj/b.py")
    assert pane_b.kind == "code"

    # Merge the split pane back into its sibling.
    assert workspace.merge_pane(pane_b.id, code.id) is True
    assert workspace.pane(pane_b.id) is None
    assert found_pane(workspace, "file", "/proj/b.py") is code
    assert isinstance(workspace.root, SplitNode)
    assert workspace.root.axis == "horizontal"

    # Move a whole pane to another pane's bottom edge, then resize the split.
    assert workspace.move_pane(code.id, session.id, "bottom") is True
    assert isinstance(workspace.root, SplitNode)
    assert workspace.root.axis == "vertical"
    assert workspace.root.ratios == [0.5, 0.5]
    assert workspace.adjust_split(workspace.root.id, 0, 0.25) is True
    assert workspace.root.ratios[0] == pytest.approx(0.75)
    assert workspace.adjust_split(workspace.root.id, 0, 5.0) is True
    assert workspace.root.ratios[0] == pytest.approx(0.88)
    assert workspace.adjust_split(workspace.root.id, 0, -5.0) is True
    assert workspace.root.ratios[0] == pytest.approx(0.12)
    assert workspace.adjust_split(workspace.root.id, 4, 0.1) is False
    assert workspace.adjust_split("missing", 0, 0.1) is False


@pytest.mark.anyio
async def test_panels_dock_to_four_edges_with_bounds_and_disabled_center(tmp_path):
    app, _page, _controller, _host, _modes = await build_app(tmp_path)
    app._tick()
    center_width, center_height = app._center_dock_size
    assert center_width > 0 and center_height > 0

    # Drag the sidebar to the top edge of the workspace.
    top_event = SimpleNamespace(
        src=SimpleNamespace(data="sidebar"),
        local_position=SimpleNamespace(x=center_width * 0.5, y=center_height * 0.05),
    )
    app._dock_center_move(top_event)
    assert app._dock_hover_edge == "top"
    assert app._center_dock_frame.border is not None
    app._dock_center_dropped(top_event)
    assert app._dock_hover_edge is None
    assert app._panel_sides["sidebar"] == "top"
    assert app._sidebar_container.height == 220
    assert app._sidebar_container.width is None
    assert app._body.controls[-1] is app._body_row

    # The top panel splitter changes height and clamps to bounds.
    app._start_panel_drag(
        "sidebar", SimpleNamespace(global_position=SimpleNamespace(y=200))
    )
    app._update_panel_drag(
        "sidebar", SimpleNamespace(global_position=SimpleNamespace(y=260))
    )
    app._end_panel_drag("sidebar")
    assert app._sidebar_container.height == 280
    app._panel_heights["sidebar"] = 10
    assert app._panel_actual_height("sidebar") == 120
    app._panel_heights["sidebar"] = 9999
    assert app._panel_actual_height("sidebar") == app._panel_max_height()
    app._panel_heights["sidebar"] = 200
    app._tick()

    # The middle of the workspace is a disabled dock drop zone.
    center_width, center_height = app._center_dock_size
    center_event = SimpleNamespace(
        src=SimpleNamespace(data="context"),
        local_position=SimpleNamespace(
            x=center_width * 0.5, y=center_height * 0.5
        ),
    )
    app._dock_center_move(center_event)
    assert app._dock_hover_edge is None
    assert app._center_dock_frame.border is None
    before = dict(app._panel_sides)
    app._dock_center_dropped(center_event)
    assert app._panel_sides == before

    # Drop the context panel on the bottom edge and resize it.
    bottom_event = SimpleNamespace(
        src=SimpleNamespace(data="context"),
        local_position=SimpleNamespace(
            x=center_width * 0.5, y=center_height * 0.95
        ),
    )
    app._dock_center_dropped(bottom_event)
    assert app._panel_sides["context"] == "bottom"
    assert app._context_container.height == 180
    assert cast(Any, app._body.controls[-1]).content is app._context_container
    app._start_panel_drag(
        "context", SimpleNamespace(global_position=SimpleNamespace(y=300))
    )
    app._update_panel_drag(
        "context", SimpleNamespace(global_position=SimpleNamespace(y=250))
    )
    app._end_panel_drag("context")
    assert app._context_container.height == 230

    # Docking onto an occupied side swaps the two panels' old sides.
    app._dock_panel("context", "right")
    assert app._panel_sides["context"] == "right"
    app._dock_panel("sidebar", "right")
    assert app._panel_sides == {"sidebar": "right", "context": "top"}
    app._dock_panel("sidebar", "center")
    assert app._panel_sides == {"sidebar": "right", "context": "top"}


@pytest.mark.anyio
async def test_file_tree_and_session_drag_sources_drop_into_panes_and_composer(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    source_a = root / "a.py"
    source_b = root / "b.py"
    source_c = root / "c.py"
    source_a.write_text("a = 1\n", encoding="utf-8")
    source_b.write_text("b = 2\n", encoding="utf-8")
    source_c.write_text("c = 3\n", encoding="utf-8")
    image = root / "pic.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n")
    a_path = str(source_a.resolve())
    b_path = str(source_b.resolve())
    c_path = str(source_c.resolve())
    image_path = str(image.resolve())
    app, _page, controller, _host, _modes = await build_app(root)
    app._tick()
    rid1 = controller.runtime_order[0]
    rid2 = await controller.new_session()
    await anyio.sleep(0.01)
    assert rid2 is not None
    controller.open_workbench(rid1)
    app._tick()

    # Sidebar file rows in files mode are drag sources.
    app._set_sidebar_mode("files")
    app._tick()
    file_drags = {
        control.data
        for control in walk_controls(app._sidebar_container.content)
        if isinstance(control, ft.Draggable)
    }
    assert f"file:{a_path}" in file_drags
    assert f"file:{b_path}" in file_drags

    # Sidebar session rows in sessions mode are drag sources.
    app._set_sidebar_mode("sessions")
    app._tick()
    session_drags = {
        control.data
        for control in walk_controls(app._sidebar_container.content)
        if isinstance(control, ft.Draggable)
    }
    assert f"session:{rid1}" in session_drags
    assert f"session:{rid2}" in session_drags

    # Open a file to create a code pane, then drop another file into it.
    app._open_file(a_path)
    app._tick()
    workspace = controller.workspace
    code = workspace.code_pane()
    session = workspace.session_pane()
    assert code is not None and session is not None
    assert app._drop_workspace_data(f"file:{b_path}", code.id, edge="center") is True
    app._tick()
    assert found_pane(workspace, "file", b_path) is code
    assert b_path in app._buffers
    assert found_tab(workspace, "file", b_path).ref == b_path

    # Dropping a file on a pane edge opens it in a new split pane.
    assert app._drop_workspace_data(f"file:{c_path}", code.id, edge="bottom") is True
    app._tick()
    new_pane = found_pane(workspace, "file", c_path)
    assert new_pane.kind == "code"
    assert new_pane.id != code.id

    # The composer accepts file drags and inserts references.
    workbench = app._workbench(rid1)
    assert isinstance(workbench._composer_target, ft.DragTarget)
    assert workbench._composer_target.group == "workspace"
    hover_event = SimpleNamespace(src=SimpleNamespace(data=f"file:{a_path}"))
    workbench._composer_drag_move(hover_event)
    assert workbench._drop_active is True
    assert cast(Any, workbench._composer.border).left.width == 2
    workbench._composer_drag_leave(hover_event)
    assert workbench._drop_active is False
    workbench._composer_drag_move(
        SimpleNamespace(src=SimpleNamespace(data=f"tab:{code.id}:missing"))
    )
    assert workbench._drop_active is False
    workbench._composer_drop_accept(hover_event)
    assert "a.py" in (workbench.editor.value or "")
    assert "@" not in (workbench.editor.value or "")
    assert workbench.state.draft == workbench.editor.value
    workbench._composer_drop_accept(
        SimpleNamespace(src=SimpleNamespace(data=f"file:{image_path}"))
    )
    assert f"@{image_path}" in (workbench.editor.value or "")

    # Dropping a session row on a pane edge splits it into a new pane.
    assert (
        app._drop_workspace_data(
            f"session:{rid2}", session.id, edge="right"
        )
        is True
    )
    app._tick()
    session_pane = found_pane(workspace, "session", rid2)
    assert session_pane.id != session.id
    assert controller.active_runtime == rid2

    # A hidden session can be reopened by dragging it onto a pane center.
    controller.close_tab(rid2)
    app._tick()
    assert rid2 in controller.hidden_runtimes
    assert workspace.find("session", rid2) is None
    session = workspace.session_pane()
    assert session is not None
    assert (
        app._drop_workspace_data(f"session:{rid2}", session.id, edge="center")
        is True
    )
    app._tick()
    assert rid2 not in controller.hidden_runtimes
    assert found_pane(workspace, "session", rid2) is session
    assert controller.active_runtime == rid2


@pytest.mark.anyio
async def test_tab_and_pane_drag_drop_split_merge_and_splitter_resize(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    source_a = root / "a.py"
    source_b = root / "b.py"
    source_a.write_text("a = 1\n", encoding="utf-8")
    source_b.write_text("b = 2\n", encoding="utf-8")
    a_path = str(source_a.resolve())
    b_path = str(source_b.resolve())
    app, _page, controller, _host, _modes = await build_app(root)
    app._tick()
    app._open_file(a_path)
    app._open_file(b_path)
    app._tick()
    workspace = controller.workspace
    code = workspace.code_pane()
    session = workspace.session_pane()
    assert code is not None and session is not None
    assert isinstance(workspace.root, SplitNode)
    tab_a = next(tab for tab in code.tabs if tab.ref == a_path)
    tab_b = next(tab for tab in code.tabs if tab.ref == b_path)

    # The rendered tabs expose draggable sources and workspace drop targets.
    rendered = walk_controls(app._workspace_host.content)
    drag_data = {
        control.data
        for control in rendered
        if isinstance(control, ft.Draggable)
    }
    assert f"pane:{code.id}" in drag_data
    assert any(data.startswith(f"tab:{code.id}:file:") for data in drag_data)
    assert any(
        isinstance(control, ft.DragTarget) and control.group == "workspace"
        for control in rendered
    )

    # Drop a tab onto another tab in the same strip to reorder it.
    app._workspace_tab_dropped(
        SimpleNamespace(src=SimpleNamespace(data=f"tab:{code.id}:{tab_a.id}")),
        code.id,
        tab_b.id,
    )
    app._tick()
    assert [tab.ref for tab in code.tabs] == [b_path, a_path]

    # Drop a tab onto another pane's strip to move it across panes.
    app._workspace_tab_dropped(
        SimpleNamespace(src=SimpleNamespace(data=f"tab:{code.id}:{tab_b.id}")),
        session.id,
        None,
    )
    app._tick()
    assert found_pane(workspace, "file", b_path) is session
    assert [tab.ref for tab in code.tabs] == [a_path]

    # Drop a tab on a pane edge to split the target pane; the source pane
    # collapses because its last tab moved out.
    app._workspace_pane_dropped(
        SimpleNamespace(src=SimpleNamespace(data=f"tab:{code.id}:{tab_a.id}")),
        session.id,
        edge="left",
    )
    app._tick()
    assert isinstance(workspace.root, SplitNode)
    assert workspace.root.axis == "horizontal"
    split_row = app._split_controls[workspace.root.id]
    assert len(getattr(split_row, "controls", [])) == 3
    pane_a = found_pane(workspace, "file", a_path)
    assert pane_a.kind == "code"
    assert workspace.focused_pane() is pane_a

    # Drop a whole pane onto another pane's center to merge tabs back.
    assert (
        app._drop_workspace_data(
            f"pane:{pane_a.id}", session.id, edge="center"
        )
        is True
    )
    app._tick()
    assert workspace.pane(pane_a.id) is None
    assert found_pane(workspace, "file", a_path) is session
    assert workspace.pane(session.id) is not None

    # Splitting out again via a tab edge creates a new pane, and moving that
    # whole pane to the bottom edge produces a vertical split.
    tab_b = found_tab(workspace, "file", b_path)
    assert (
        app._drop_workspace_data(
            f"tab:{session.id}:{tab_b.id}", session.id, edge="right"
        )
        is True
    )
    app._tick()
    assert isinstance(workspace.root, SplitNode)
    assert workspace.root.axis == "horizontal"
    new_pane = found_pane(workspace, "file", b_path)
    assert new_pane.id != session.id
    assert (
        app._drop_workspace_data(
            f"pane:{new_pane.id}", session.id, edge="bottom"
        )
        is True
    )
    app._tick()
    assert isinstance(workspace.root, SplitNode)
    assert workspace.root.axis == "vertical"
    split_column = app._split_controls[workspace.root.id]
    assert len(getattr(split_column, "controls", [])) == 3

    # Drag the vertical divider: ratios and child flex both update.
    node = workspace.root
    app._start_split_drag(
        node.id, 0, SimpleNamespace(global_position=SimpleNamespace(y=200))
    )
    app._update_split_drag(
        node.id, 0, SimpleNamespace(global_position=SimpleNamespace(y=280))
    )
    assert node.ratios[0] > 0.5
    children = app._split_children[node.id]
    assert cast(int, children[0].expand) > cast(int, children[1].expand)
    app._end_split_drag(node.id, 0)
    app._tick()
    assert node.ratios[0] > 0.5

    # Edge hot zones and hover highlight for a pane drop target.
    pane_id = workspace.panes()[0].id
    width, height = app._pane_sizes[pane_id]
    assert (
        app._edge_for_position(
            pane_id,
            SimpleNamespace(
                local_position=SimpleNamespace(x=width * 0.05, y=height * 0.5)
            ),
        )
        == "left"
    )
    assert (
        app._edge_for_position(
            pane_id,
            SimpleNamespace(
                local_position=SimpleNamespace(x=width * 0.95, y=height * 0.5)
            ),
        )
        == "right"
    )
    assert (
        app._edge_for_position(
            pane_id,
            SimpleNamespace(
                local_position=SimpleNamespace(x=width * 0.5, y=height * 0.05)
            ),
        )
        == "top"
    )
    assert (
        app._edge_for_position(
            pane_id,
            SimpleNamespace(
                local_position=SimpleNamespace(x=width * 0.5, y=height * 0.95)
            ),
        )
        == "bottom"
    )
    center_event = SimpleNamespace(
        local_position=SimpleNamespace(x=width * 0.5, y=height * 0.5)
    )
    assert app._edge_for_position(pane_id, center_event) == "center"
    app._workspace_pane_drag_move(pane_id, center_event)
    assert app._drag_hover == (pane_id, "center")
    assert app._pane_controls[pane_id].border is not None
    app._workspace_pane_drag_leave(pane_id)
    assert app._drag_hover is None
    assert app._pane_controls[pane_id].border is None


def test_workspace_model_keeps_session_and_file_tabs_separate():
    workspace = Workspace()
    workspace.sync_sessions(["r1", "r2"], "r1", {"r1": "Chat", "r2": "Other"})
    assert isinstance(workspace.root, Pane)
    assert workspace.root.kind == "session"
    assert [tab.ref for tab in workspace.root.tabs] == ["r1", "r2"]
    active_tab = workspace.root.active()
    assert active_tab is not None and active_tab.title == "Chat"

    first, created = workspace.open_file("/proj/a.py")
    assert created is True
    assert first.title == "a.py"
    assert isinstance(workspace.root, SplitNode)
    assert [child.kind for child in workspace.root.children if isinstance(child, Pane)] == [
        "session",
        "code",
    ]
    code = workspace.code_pane()
    assert code is not None
    assert workspace.focused_pane() is code
    assert workspace.active_file() == "/proj/a.py"

    duplicate, created_again = workspace.open_file("/proj/a.py")
    assert created_again is False
    assert duplicate is first
    assert len(code.tabs) == 1

    second, created = workspace.open_file("/proj/b.py")
    assert created is True
    assert workspace.open_files() == ["/proj/a.py", "/proj/b.py"]
    assert workspace.active_file() == "/proj/b.py"
    assert workspace.activate_file("/proj/a.py") is True

    session = workspace.session_pane()
    assert session is not None
    assert workspace.focus(session.id) is True
    # Selecting a conversation keeps the file selected in the code pane.
    assert workspace.active_file() == "/proj/a.py"
    assert [tab.ref for tab in session.tabs] == ["r1", "r2"]

    assert workspace.close_file("/proj/a.py") is True
    assert workspace.active_file() == "/proj/b.py"
    assert workspace.close_file("/proj/b.py") is True
    assert workspace.open_files() == []
    assert workspace.code_pane() is None
    assert isinstance(workspace.root, Pane)
    assert workspace.root.kind == "session"
    assert workspace.focused_pane() is workspace.root
    _ = second


def test_shared_action_button_hint_reads_the_front_keymap():
    action = {
        "name": "allow",
        "label": "allow",
        "key": "approve",
        "tone": "success",
    }
    assert action_hint(action, {"approve": "y"}) == "allow (y)"
    assert action_hint(action, {}) == "allow"
    assert action_hint({"name": "allow", "label": "allow (y)", "key": "approve"}, {"approve": "y"}) == "allow (y)"


def test_gui_defaults_keep_existing_actions_and_add_ab_actions():
    for name in (
        "submit_prompt",
        "prompt_newline",
        "cancel_turn",
        "approve",
        "refuse",
        "always",
        "toggle_detail",
        "open_changes",
    ):
        assert name in GUI_DEFAULTS
    assert GUI_DEFAULTS["command_palette"] == ("ctrl+k",)
    assert GUI_DEFAULTS["new_session"] == ("ctrl+n",)
    assert GUI_DEFAULTS["focus_center"] == ("ctrl+1",)
    assert GUI_DEFAULTS["toggle_sidebar"] == ("ctrl+b",)
    assert GUI_DEFAULTS["close_tab"] == ("ctrl+w",)
    assert GUI_DEFAULTS["next_tab"] == ("ctrl+tab",)
    assert GUI_DEFAULTS["prev_tab"] == ("ctrl+shift+tab",)
    assert GUI_DEFAULTS["focus_pane_next"] == ("ctrl+alt+right",)
    assert GUI_DEFAULTS["focus_pane_prev"] == ("ctrl+alt+left",)
    assert GUI_DEFAULTS["split_toggle"] == ("ctrl+shift+s",)


@pytest.mark.anyio
async def test_english_ui_renders_sidebar_appbar_composer_inbox_and_editor(tmp_path):
    from coco.flet import i18n
    from coco.flet.code_editor import CodeEditor

    root = tmp_path / "proj"
    root.mkdir()
    source = root / "app.py"
    source.write_text("x = 1\n", encoding="utf-8")
    i18n.set_language("en")
    try:
        app, _page, controller, _host, _modes = await build_app(root)
        rid = controller.runtime_order[0]
        controller.open_workbench(rid)
        app._tick()

        appbar_texts = walk_texts(app.root)
        assert any("Search projects, sessions, commands…" in text for text in appbar_texts)
        assert not any("收件箱" in text for text in appbar_texts)
        assert any("Inbox" in text for text in appbar_texts)

        sidebar_texts = walk_texts(app._sidebar_container.content)
        assert any(text == "Project" for text in sidebar_texts)
        assert any("Add project" in text for text in sidebar_texts)
        assert any(text == "Session" for text in sidebar_texts)

        workbench = app._workbench(rid)
        assert workbench.editor.hint_text == "Message coco…"
        assert workbench.model_selector.tooltip == "Choose model"
        assert workbench.attach_button.tooltip == "Add image"
        assert workbench._hint_right.value == (
            "Enter to send · Shift+Enter for newline · / commands · @ files"
        )
        assert any(
            "Start a conversation" in text for text in walk_texts(workbench.control)
        )

        app._toggle_inbox()
        app._tick()
        inbox_texts = walk_texts(app._context_container.content)
        assert any(text == "Inbox" for text in inbox_texts)
        assert any("Nothing pending" in text for text in inbox_texts)
        assert any("All 0" in text for text in inbox_texts)

        app._open_file(str(source.resolve()))
        app._tick()
        editor = app._editor_view(str(source.resolve()))
        assert isinstance(editor._editor, CodeEditor)
        labels = editor._editor.labels
        assert labels["add_note_tooltip"] == "Add note (Ctrl+Alt+N)"
        assert labels["note_chip"] == "Notes"
        assert labels["add_note_hint"] == "Add note · Ctrl+Alt+N"
        assert labels["note_heading"] == "Note · {line}"
        assert labels["note_hint"] == "Write a note…"
        assert labels["note_validation"] == "Enter a note"
        assert labels["cancel"] == "Cancel"
        assert labels["save_note"] == "Save note"
        assert labels["save_send"] == "Save & send"
        assert labels["add_note"] == "Add note"
        header_texts = walk_texts(editor._header_box)
        assert any("Annotations" in text for text in header_texts)
        assert any("Revert" in text for text in header_texts)

        editor._editor.value = "x = 2\n"
        editor._changed()
        app._tick()
        assert any("Modified" in text for text in walk_texts(editor._header_box))
        assert any("Save" in text for text in walk_texts(editor._header_box))
    finally:
        i18n.set_language("zh")


@pytest.mark.anyio
async def test_more_menu_language_toggle_rebuilds_and_keeps_runtime_state(tmp_path):
    from coco.agent import state
    from coco.flet import i18n

    root = tmp_path / "proj"
    root.mkdir()
    source = root / "app.py"
    source.write_text("x = 1\n", encoding="utf-8")
    app, _page, controller, _host, _modes = await build_app(root)
    rid = controller.runtime_order[0]
    controller.open_workbench(rid)
    app._tick()
    path = str(source.resolve())
    app._open_file(path)
    app._tick()
    editor = app._editor_view(path)
    editor.add_annotation("keep note")
    app._tick()
    workbench = app._workbench(rid)
    shot = root / "shot.png"
    workbench._pending_paths.append(str(shot))
    workbench.editor.value = "draft text"
    workbench._editor_changed()
    app._tick()
    draft_state = controller.views[rid].state

    menu = app._show_more()
    assert menu is not None
    labels = [cast(Any, item.content).value for item in menu.items]
    assert "语言：English" in labels  # noqa: RUF001
    language_item = next(
        item
        for item in menu.items
        if cast(Any, item.content).value == "语言：English"  # noqa: RUF001
    )
    assert language_item.on_click is not None
    cast(Any, language_item.on_click)(None)

    assert i18n.current_language() == "en"
    assert state.read_gui()["language"] == "en"
    assert app.config.language == "en"
    assert controller.active_runtime == rid
    assert controller.views[rid].state is draft_state
    assert draft_state.draft == "draft text"

    rebuilt = app._workbench(rid)
    assert rebuilt._pending_paths == [str(shot)]
    assert rebuilt.editor.value == "draft text"
    assert rebuilt.editor.hint_text == "Message coco…"

    restored = app._editor_view(path)
    assert [item.note for item in restored.annotations] == ["keep note"]
    assert restored._editor.labels["add_note_tooltip"] == "Add note (Ctrl+Alt+N)"
    message = restored.annotations[0].format_message()
    assert "Code annotation · app.py · L1" in message
    assert "Annotation: keep note" in message

    assert any("Inbox" in text for text in walk_texts(app.root))
    menu = app._show_more()
    assert menu is not None
    labels = [cast(Any, item.content).value for item in menu.items]
    assert "Language: 中文" in labels
    back_item = next(
        item
        for item in menu.items
        if cast(Any, item.content).value == "Language: 中文"
    )
    assert back_item.on_click is not None
    cast(Any, back_item.on_click)(None)

    assert i18n.current_language() == "zh"
    assert state.read_gui()["language"] == "zh"
    assert app.config.language == "zh"
    assert controller.views[rid].state is draft_state
    assert app._workbench(rid)._pending_paths == [str(shot)]
    restored_zh = app._editor_view(path)
    assert restored_zh._editor.labels["add_note_tooltip"] == "添加笔记 (Ctrl+Alt+N)"
    assert [item.note for item in restored_zh.annotations] == ["keep note"]



# -- resource-driven generic rendering, aggregation and boundaries -------------


@pytest.mark.anyio
async def test_generic_component_renderers_cover_the_contract_vocabulary(tmp_path):
    from coco.agent.front_kernel import FrontKernel
    from coco.api.front import ResourceSnapshotFrame
    from coco.flet import resource_views
    from coco.flet.presentation import FLET_MANIFEST

    session = _session_resource(
        "sess-1", title="chat", model="local/fast", namespace="runtime-1"
    )
    model = _model_resource(
        "local/fast", label="local / fast (echo-1)", namespace="runtime-1"
    )
    approval = _approval_resource()
    change = _resource(
        "Change",
        "change-1",
        namespace="sess-1",
        version=3,
        spec={
            "session": "sess-1",
            "path": "one.py",
            "verb": "edited",
            "added": 1,
            "removed": 1,
            "patch": "--- a\n+++ b\n-x\n+y",
            "order": 1,
        },
        status={"turn": "1"},
    )
    turn = _resource(
        "Turn",
        "turn-1",
        namespace="sess-1",
        version=4,
        spec={},
        status={
            "session": "sess-1",
            "state": "error",
            "model": "local/fast",
            "started_at": 1.0,
            "retry": {"reason": "", "attempt": 0},
            "rounds": 1,
            "model_calls": 1,
            "tool_calls": 0,
            "error": {"category": "provider", "text": "boom"},
            "closing": False,
        },
    )
    task = _resource(
        "Task",
        "t1",
        namespace="runtime-1",
        version=5,
        spec={"command": "sleep 1", "cwd": "/w", "session": "sess-1"},
        status={
            "state": "running",
            "exit_code": None,
            "started_at": 1.0,
            "finished_at": None,
            "log_tail": "starting",
        },
    )
    notice_spec = {
        "level": "warning",
        "text": "heads up",
        "source": "demo",
        "session": None,
        "dismissed": False,
    }
    notice = _resource(
        "Notice",
        "n1",
        namespace="runtime-1",
        version=6,
        spec=notice_spec,
        status=notice_spec,
    )
    status_spec = {
        "id": "alpha",
        "value": "on",
        "active": True,
    }
    item = _resource(
        "StatusItem",
        "custom",
        namespace="runtime-1",
        version=7,
        spec=status_spec,
        status=status_spec,
    )
    call = _resource(
        "ToolCall",
        "call-1",
        namespace="sess-1",
        version=8,
        spec={"session": "sess-1", "call": "c1", "tool": "screenshot", "args": {}},
        status={
            "phase": "succeeded",
            "headline": "screenshot",
            "meta": "1 line",
            "detail": "done",
            "body": "finished",
            "failed": False,
            "duration": 0.2,
            "syntax": "",
        },
    )
    kernel = FrontKernel(FLET_MANIFEST)
    kernel.configure("runtime-1", FrontSnapshot(definitions=_definitions()))
    kernel.set_session("runtime-1", "sess-1")
    kernel.apply_snapshot(
        ResourceSnapshotFrame(
            runtime="runtime-1",
            resources=(
                session,
                model,
                approval,
                change,
                turn,
                task,
                notice,
                item,
                call,
            ),
            resource_version=8,
        )
    )
    tokens = theme.DARK
    keys = {"approve": "y", "refuse": "n", "always": "a"}

    models = kernel.views(runtime="runtime-1", surface="overlay", kind=_definition("Model").type)[0]
    assert models.view.component == "list"
    list_control = resource_views.render_list(
        models.view, tokens=tokens, keys=keys, on_row=lambda row: None
    )
    assert any("models" in text for text in walk_texts(list_control))
    assert any("local / fast (echo-1)" in text for text in walk_texts(list_control))

    form = kernel.action_form(
        "runtime-1",
        _definition("Model").type,
        "select",
        namespace="runtime-1",
        name="local/fast",
    )
    assert form is not None
    form_control, fields = resource_views.render_form(
        form.view,
        tokens=tokens,
        keys=keys,
        values={"session": "draft"},
        error="field session: bad",
    )
    assert "session" in fields and fields["session"].value == "draft"
    assert any("field session: bad" in text for text in walk_texts(form_control))

    approval_views = kernel.views(runtime="runtime-1", kind=_definition("Approval").type)
    bar = next(k for k in approval_views if k.view.surface == "bar").view
    clicked: list[Mapping[str, Any]] = []
    bar_control = resource_views.render_bar(
        bar, tokens=tokens, keys=keys, on_action=clicked.append
    )
    assert any("allow (y)" in text for text in walk_texts(bar_control))
    allow_button = next(
        control
        for control in walk_controls(bar_control)
        if getattr(control, "on_click", None) is not None
        and any("allow (y)" in text for text in walk_texts(control))
    )
    allow_button.on_click(None)
    assert clicked and clicked[0]["name"] == "allow"

    detail_view = next(
        k.view for k in approval_views if k.view.component == "detail"
    )
    detail_control = resource_views.render_detail(detail_view, tokens=tokens)
    detail_texts = walk_texts(detail_control)
    assert any("run_command" in text for text in detail_texts)
    assert any("pytest -q tests/test_parser.py" in text for text in detail_texts)

    change_view = kernel.views(runtime="runtime-1", surface="inspector", kind=_definition("Change").type)[0].view
    assert change_view.component == "inspector"
    inspector_control = resource_views.render_inspector(change_view, tokens=tokens)
    inspector_texts = walk_texts(inspector_control)
    assert any("one.py" in text for text in inspector_texts)
    assert any("edited" in text for text in inspector_texts)
    assert any("-x" in text for text in inspector_texts)

    task_inspector = kernel.views(runtime="runtime-1", surface="inspector", kind=_definition("Task").type)[0].view
    task_control = resource_views.render_inspector(task_inspector, tokens=tokens)
    assert any("sleep 1" in text for text in walk_texts(task_control))

    inline_view = next(
        k.view
        for k in kernel.views(runtime="runtime-1", surface="inline")
        if k.view.kind == _definition("ToolCall").type
    )
    inline_control = resource_views.render_inline(inline_view, tokens=tokens)
    inline_texts = walk_texts(inline_control)
    assert any("screenshot" in text for text in inline_texts)
    assert any("0.2s" in text for text in inline_texts)
    assert any("finished" in text for text in inline_texts)

    notice_inline = next(
        k.view
        for k in kernel.views(runtime="runtime-1", surface="inline")
        if k.view.kind == _definition("Notice").type
    )
    assert any("heads up" in text for text in walk_texts(resource_views.render_inline(notice_inline, tokens=tokens)))

    inbox_views = kernel.views(runtime="runtime-1", surface="inbox")
    inbox_categories = {
        (k.view.kind.rsplit("/", 1)[-1], k.view.data["category"]) for k in inbox_views
    }
    assert ("Approval", "decision") in inbox_categories
    assert ("Task", "decision") in inbox_categories
    assert ("Turn", "failed") in inbox_categories
    assert ("Notice", "decision") in inbox_categories
    for kernel_view in inbox_views:
        summary = resource_views.render_inbox(
            kernel_view.view,
            tokens=tokens,
            keys=keys,
            on_action=lambda action: None,
            on_open=lambda: None,
        )
        detail_control = resource_views.render_inbox(
            kernel_view.view, tokens=tokens, keys=keys, detail=True
        )
        assert summary is not None and detail_control is not None

    status_views = kernel.views(runtime="runtime-1", surface="status")
    labels = {resource_views.status_text(k.view) for k in status_views}
    assert any("model" in text for text in labels)
    assert any(text == "state error" for text in labels)
    assert any(text == "alpha on" for text in labels)
    for kernel_view in status_views:
        assert resource_views.status_control(kernel_view.view, tokens=tokens) is not None

    # Every component dispatches through the one generic render_view entry.
    for component, sample in (
        ("list", models.view),
        ("form", form.view),
        ("detail", detail_view),
        ("bar", bar),
        ("inline", inline_view),
        ("status", status_views[0].view),
        ("inspector", change_view),
        ("inbox", inbox_views[0].view),
    ):
        assert sample.component == component
        assert resource_views.render_view(sample, tokens=tokens, keys=keys) is not None


def test_projection_is_consistent_across_front_manifests():
    from coco.agent.presentation import ProjectionContext, project
    from coco.agent.tui_presentation import TUI_MANIFEST
    from coco.flet.presentation import FLET_MANIFEST
    from coco.flet.resource_views import render_inline

    call = _resource(
        "ToolCall",
        "call-1",
        namespace="sess-1",
        spec={"session": "sess-1", "call": "c1", "tool": "edit_file", "args": {}},
        status={
            "phase": "succeeded",
            "headline": "edit_file",
            "meta": "1 line",
            "detail": "done",
            "body": "--- a\n+++ b\n-x\n+y",
            "failed": False,
            "duration": 0.25,
            "syntax": "diff",
        },
    )
    definition = _definition("ToolCall")
    context = ProjectionContext(session="sess-1")
    tui = project(TUI_MANIFEST, definition, [call], context)[0]
    gui = project(FLET_MANIFEST, definition, [call], context)[0]
    for view in (tui, gui):
        assert view.surface == "inline"
        assert view.data["headline"] == "edit_file"
        assert view.data["meta"] == "1 line"
        assert view.data["duration"] == 0.25
        assert view.data["failed"] is False
        assert view.data["format"] == "code"
        assert view.data["syntax"] == "diff"
        assert view.data["body"] == "--- a\n+++ b\n-x\n+y"

    gui_control = render_inline(gui, tokens=theme.DARK)
    gui_texts = walk_texts(gui_control)
    assert any("-x" in text for text in gui_texts)


@pytest.mark.anyio
async def test_action_key_hints_and_bar_keys_follow_the_gui_keymap(tmp_path):
    chords = {**GUI_DEFAULTS, "approve": ("ctrl+y",)}
    app, _page, controller, host, _modes = await build_app(tmp_path, chords=chords)
    rid = controller.runtime_order[0]
    port = host.ports[0]
    controller.open_workbench(rid)
    port.push_resource("added", _approval_resource())
    app._tick()
    workbench = app._workbench(rid)
    texts = walk_texts(workbench._bar_box)
    assert any("allow (ctrl+y)" in text for text in texts)
    assert any("deny (n)" in text for text in texts)
    assert any("always (a)" in text for text in texts)

    app._on_keyboard(key("y", ctrl=True))
    await anyio.sleep(0.01)
    assert port.intents[-1].action == "allow"
    assert port.intents[-1].kind == _definition("Approval").type


@pytest.mark.anyio
async def test_multi_runtime_inbox_inspector_status_aggregate_with_runtime_prefix(
    tmp_path,
):
    app, _page, controller, host, _modes = await build_app(tmp_path)
    rid1 = controller.runtime_order[0]
    port1 = host.ports[0]
    port1.push_resource(
        "added",
        _approval_resource(
            "a1", namespace="s1", question="question one"
        ),
    )
    port1.push_resource(
        "added",
        _resource(
            "Change",
            "change-1",
            namespace="s1",
            spec={
                "session": "s1",
                "path": "one.py",
                "verb": "edited",
                "added": 1,
                "removed": 0,
                "patch": (),
                "order": 1,
            },
            status={"turn": "1"},
        ),
    )
    alpha = {
        "id": "alpha",
        "value": "1",
        "active": True,
    }
    port1.push_resource(
        "added",
        _resource(
            "StatusItem",
            "alpha",
            namespace=rid1,
            spec=alpha,
            status=alpha,
        ),
    )

    second = await controller.create_runtime(new=True)
    rid2 = second.ref.runtime
    port2 = host.ports[1]
    assert rid2 != rid1
    port2.push_resource(
        "added",
        _approval_resource(
            "a2", namespace="s2", question="question two", version=2
        ),
    )
    port2.push_resource(
        "added",
        _resource(
            "Task",
            "t2",
            namespace=rid2,
            version=2,
            spec={"command": "sleep", "cwd": "/w", "session": "s2"},
            status={
                "state": "running",
                "exit_code": None,
                "started_at": 1.0,
                "finished_at": None,
                "log_tail": "",
            },
        ),
    )
    beta = {
        "id": "beta",
        "value": "2",
        "active": False,
    }
    port2.push_resource(
        "added",
        _resource(
            "StatusItem",
            "beta",
            namespace=rid2,
            version=3,
            spec=beta,
            status=beta,
        ),
    )
    app._tick()

    # Inbox aggregates every runtime's inbox views with runtime-prefixed ids.
    items = controller.inbox_views("all")
    identities = [controller.inbox_item_id(item) for item in items]
    assert len(items) == 3
    assert len(set(identities)) == 3
    assert any(identity.startswith(f"{rid1}:") for identity in identities)
    assert any(identity.startswith(f"{rid2}:") for identity in identities)
    assert controller.inbox_counts()["decision"] == 3
    app._toggle_inbox()
    app._tick()
    inbox_texts = walk_texts(app._context_container.content)
    assert any("question one" in text for text in inbox_texts)
    assert any("question two" in text for text in inbox_texts)
    assert any("task sleep" in text for text in inbox_texts)
    assert any(rid1 in text for text in inbox_texts)
    assert any(rid2 in text for text in inbox_texts)

    target = next(
        item
        for item in items
        if item.runtime == rid2
        and item.kind == _definition("Approval").type
    )
    controller.open_inbox_detail(controller.inbox_item_id(target))
    app._tick()
    detail_texts = walk_texts(app._context_container.content)
    assert any("question two" in text for text in detail_texts)
    assert not any("question one" in text for text in detail_texts)
    controller.close_inbox()
    app._tick()

    # Inspector aggregates every runtime's inspector views, prefixed by runtime.
    app._tick()
    inspector_texts = walk_texts(app._context_container.content)
    assert any("one.py" in text for text in inspector_texts)
    assert any("sleep" in text for text in inspector_texts)
    assert any(rid1 in text for text in inspector_texts)
    assert any(rid2 in text for text in inspector_texts)

    # Status bar aggregates every runtime's status views, runtime-prefixed.
    app._tick()
    status_line = app._status_text.value
    assert "alpha 1" in status_line
    assert "beta 2" in status_line
    assert f"{rid1}: " in status_line
    assert f"{rid2}: " in status_line

    # Bar key actions route to the runtime that owns the view.
    before = len(port1.intents)
    assert controller.submit_bar_key(rid2, "approve") is True
    await anyio.sleep(0.01)
    assert port2.intents[-1].action == "allow"
    assert port2.intents[-1].namespace == "s2"
    assert len(port1.intents) == before


@pytest.mark.anyio
async def test_front_local_state_never_enters_resources_or_intents(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    source = root / "app.py"
    source.write_text("x = 1\n", encoding="utf-8")
    app, _page, controller, host, _modes = await build_app(root)
    rid = controller.runtime_order[0]
    port = host.ports[0]
    controller.open_workbench(rid)
    app._tick()
    workbench = app._workbench(rid)

    # Drafts, editor buffers, notes, theme/language and workspace layout are
    # front-local: none of them reaches the resource channel or its store.
    workbench.editor.value = "unsubmitted draft"
    workbench._editor_changed()
    app._open_file(str(source.resolve()))
    app._tick()
    editor = app._editor_view(str(source.resolve()))
    editor._editor.value = "x = 2\n"
    editor._changed()
    app._tick()
    app._toggle_theme()
    app._tick()
    app.toggle_language()
    app._tick()
    assert port.intents == []
    assert controller.kernel.resources(rid) == ()
    assert controller.inbox_views() == ()
    snapshot = controller.workspace.snapshot()
    assert snapshot["root"]["type"] in ("pane", "split")
    expected_path = str(source.resolve())
    assert expected_path.replace("\\", "\\\\") in repr(snapshot)
    assert controller.views[rid].state.draft == "unsubmitted draft"
    assert editor.buffer.dirty is True


def test_flet_front_has_no_legacy_panel_or_tool_view_code():
    import importlib.util

    assert importlib.util.find_spec("coco.flet.panels") is None
    assert importlib.util.find_spec("coco.flet.inspector") is None
    source_dir = (
        Path(__file__).resolve().parents[1]
        / "packages"
        / "coco-flet"
        / "src"
        / "coco"
        / "flet"
    )
    forbidden = (
        "PanelRequest",
        "PanelView",
        "PanelSpec",
        "PanelHost",
        "PanelFront",
        "PanelOption",
        "PanelField",
        "PanelAction",
        "UiSpec",
        "ToolView",
        "tool_view_nodes",
        "panel_surfaces",
        "Gate",
        "Console",
        "open_panel(",
        "show_panel",
        "close_panel",
        "submit_panel(",
        "answer_approval(",
        "ToolBlock",
        "ChangeCard",
        "state.approval",
        "state.changes",
        "state.tasks",
        "state.usage_log",
    )
    hits = [
        (path.name, token)
        for path in source_dir.glob("*.py")
        for token in forbidden
        if token in path.read_text(encoding="utf-8")
    ]
    assert hits == []

@pytest.mark.anyio
async def test_notice_renders_as_inline_record_and_dismisses_through_intent(tmp_path):
    app, _page, controller, host, _modes = await build_app(tmp_path)
    rid = controller.runtime_order[0]
    port = host.ports[0]
    controller.open_workbench(rid)
    app._tick()
    notice_spec = {
        "level": "warning",
        "text": "inline heads up",
        "source": "demo",
        "session": None,
        "dismissed": False,
    }
    notice = _resource(
        "Notice",
        "inline-1",
        namespace=rid,
        version=1,
        spec=notice_spec,
        status=notice_spec,
    )
    port.push_resource("added", notice)
    app._tick()
    assert any(
        "inline heads up" in text
        for text in walk_texts(app._workbench(rid)._transcript)
    )

    item = next(
        item
        for item in controller.inbox_views("all")
        if item.view.name == "inline-1"
    )
    controller.open_inbox_detail(controller.inbox_item_id(item))
    app._tick()
    inbox_bar = controller.inbox_view(controller.inbox_item_id(item))
    assert inbox_bar is not None
    dismiss = next(
        action
        for action in inbox_bar.view.data["actions"]
        if action["name"] == "dismiss"
    )
    controller.trigger_action(rid, inbox_bar, dismiss)
    await anyio.sleep(0.01)
    assert port.intents[-1].action == "dismiss"
    assert port.intents[-1].kind == _definition("Notice").type
