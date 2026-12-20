"""A small, dependency-free LSP client for editor diagnostics.

The client starts one language server per ``(project root, server)`` pair,
keeps documents in sync through ``didOpen`` / ``didChange`` and surfaces
``textDocument/publishDiagnostics`` notifications to the UI.  Servers are
optional: a missing executable is reported and the editor keeps working.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import contextlib
import json
from pathlib import Path
import shutil
import subprocess
import threading
import urllib.parse
from typing import Any

from coco.flet.i18n import t

_MONO = "monospace"


@dataclass(frozen=True, slots=True)
class LspServerSpec:
    name: str
    command: tuple[str, ...]
    language_id: str


@dataclass(frozen=True, slots=True)
class LspDiagnostic:
    line: int
    character: int
    end_line: int
    end_character: int
    severity: int
    message: str
    source: str = ""

    @property
    def line_label(self) -> str:
        return f"{self.line + 1}:{self.character + 1}"

    @property
    def severity_name(self) -> str:
        return {1: "error", 2: "warning", 3: "info", 4: "hint"}.get(
            self.severity, "info"
        )


#: File suffixes and the language servers they try, in order.
_DEFAULT_SERVERS: tuple[tuple[tuple[str, ...], LspServerSpec], ...] = (
    ((".py", ".pyi"), LspServerSpec("pyright", ("pyright-langserver", "--stdio"), "python")),
    ((".ts",), LspServerSpec("typescript", ("typescript-language-server", "--stdio"), "typescript")),
    ((".tsx",), LspServerSpec("typescript", ("typescript-language-server", "--stdio"), "typescriptreact")),
    ((".js", ".mjs", ".cjs"), LspServerSpec("typescript", ("typescript-language-server", "--stdio"), "javascript")),
    ((".jsx",), LspServerSpec("typescript", ("typescript-language-server", "--stdio"), "javascriptreact")),
    ((".rs",), LspServerSpec("rust-analyzer", ("rust-analyzer",), "rust")),
    ((".c", ".h"), LspServerSpec("clangd", ("clangd",), "c")),
    ((".cc", ".cpp", ".cxx", ".hpp", ".hh"), LspServerSpec("clangd", ("clangd",), "cpp")),
)


def server_for(path: str | Path) -> LspServerSpec | None:
    """The configured server for a path, if its executable is available."""
    suffix = Path(path).suffix.lower()
    for suffixes, spec in _DEFAULT_SERVERS:
        if suffix not in suffixes:
            continue
        executable = spec.command[0]
        if shutil.which(executable) or Path(executable).exists():
            return spec
        return None
    return None


def _uri_to_path(uri: str) -> str:
    parsed = urllib.parse.urlparse(uri)
    path = urllib.parse.unquote(parsed.path)
    if parsed.netloc and parsed.netloc != "localhost":
        path = f"//{parsed.netloc}{path}"
    if len(path) > 2 and path[0] == "/" and path[2] == ":":
        path = path[1:]
    return str(Path(path))


def _parse_diagnostics(params: Mapping[str, Any]) -> tuple[str, tuple[LspDiagnostic, ...]]:
    uri = str(params.get("uri", ""))
    values: list[LspDiagnostic] = []
    raw = params.get("diagnostics", ())
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, Mapping):
                continue
            range_value = item.get("range", {})
            start = range_value.get("start", {}) if isinstance(range_value, Mapping) else {}
            end = range_value.get("end", {}) if isinstance(range_value, Mapping) else {}
            message = item.get("message", "")
            values.append(
                LspDiagnostic(
                    line=int(start.get("line", 0)) if isinstance(start, Mapping) else 0,
                    character=int(start.get("character", 0))
                    if isinstance(start, Mapping)
                    else 0,
                    end_line=int(end.get("line", 0)) if isinstance(end, Mapping) else 0,
                    end_character=int(end.get("character", 0))
                    if isinstance(end, Mapping)
                    else 0,
                    severity=int(item.get("severity", 3)),
                    message=str(message),
                    source=str(item.get("source", "")),
                )
            )
    return _uri_to_path(uri), tuple(values)


class LspClient:
    """One subprocess language server with JSON-RPC framing over stdio."""

    def __init__(
        self,
        root: Path,
        spec: LspServerSpec,
        *,
        on_diagnostics: Callable[[str, tuple[LspDiagnostic, ...]], None],
    ) -> None:
        self.root = root.resolve()
        self.spec = spec
        self._on_diagnostics = on_diagnostics
        self._process: subprocess.Popen[bytes] | None = None
        self._reader: threading.Thread | None = None
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[int, Callable[[Any, Any], None]] = {}
        self._next_id = 1
        self._initialized = threading.Event()
        self._closed = threading.Event()
        self._queued_notifications: list[dict[str, Any]] = []
        self._documents: dict[str, tuple[str, int, str]] = {}
        self.error: str | None = None

    @property
    def alive(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def start(self) -> None:
        try:
            self._process = subprocess.Popen(
                list(self.spec.command),
                cwd=str(self.root),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            self.error = str(exc)
            raise
        self._reader = threading.Thread(
            target=self._read_loop, name=f"lsp-{self.spec.name}", daemon=True
        )
        self._reader.start()
        self._request(
            "initialize",
            {
                "processId": None,
                "rootUri": self.root.as_uri(),
                "capabilities": {
                    "textDocument": {
                        "synchronization": {"didSave": True},
                        "publishDiagnostics": {"relatedInformation": False},
                    },
                    "workspace": {"workspaceFolders": True},
                },
                "workspaceFolders": [
                    {"uri": self.root.as_uri(), "name": self.root.name}
                ],
            },
            self._initialized_result,
        )

    def _initialized_result(self, result: Any, error: Any) -> None:
        if self._closed.is_set():
            return
        self._initialized.set()
        self._write({"jsonrpc": "2.0", "method": "initialized", "params": {}})
        with self._pending_lock:
            queued, self._queued_notifications = self._queued_notifications, []
        for payload in queued:
            self._write(payload)

    def _write(self, payload: dict[str, Any]) -> None:
        process = self._process
        if process is None or process.stdin is None or self._closed.is_set():
            return
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        frame = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
        with self._write_lock:
            try:
                process.stdin.write(frame)
                process.stdin.flush()
            except (BrokenPipeError, OSError):
                self.error = "language server closed its input"

    def _request(
        self,
        method: str,
        params: Any,
        callback: Callable[[Any, Any], None] | None = None,
    ) -> int:
        with self._pending_lock:
            request_id = self._next_id
            self._next_id += 1
            if callback is not None:
                self._pending[request_id] = callback
        self._write(
            {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        )
        return request_id

    def _notify(self, method: str, params: Any) -> None:
        payload = {"jsonrpc": "2.0", "method": method, "params": params}
        if method != "initialized" and not self._initialized.is_set():
            with self._pending_lock:
                self._queued_notifications.append(payload)
            return
        self._write(payload)

    def _read_loop(self) -> None:
        process = self._process
        if process is None or process.stdout is None:
            return
        stream = process.stdout
        while not self._closed.is_set():
            message = self._read_message(stream)
            if message is None:
                break
            self._handle_message(message)

    @staticmethod
    def _read_message(stream: Any) -> dict[str, Any] | None:
        headers: dict[str, str] = {}
        while True:
            line = stream.readline()
            if not line:
                return None
            if line in (b"\r\n", b"\n"):
                break
            try:
                text = line.decode("ascii", errors="replace").strip()
            except Exception:
                continue
            if ":" in text:
                key, value = text.split(":", 1)
                headers[key.strip().lower()] = value.strip()
        try:
            length = int(headers.get("content-length", "0"))
        except ValueError:
            return None
        if length <= 0:
            return None
        body = stream.read(length)
        if not body or len(body) < length:
            return None
        try:
            parsed = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        return parsed if isinstance(parsed, dict) else None

    def _handle_message(self, message: dict[str, Any]) -> None:
        if "method" in message:
            method = str(message.get("method", ""))
            if "id" in message:
                result: Any = None
                if method == "workspace/workspaceFolders":
                    result = [{"uri": self.root.as_uri(), "name": self.root.name}]
                elif method == "workspace/configuration":
                    result = []
                self._write({"jsonrpc": "2.0", "id": message["id"], "result": result})
                return
            if method == "textDocument/publishDiagnostics":
                params = message.get("params", {})
                if isinstance(params, Mapping):
                    path, diagnostics = _parse_diagnostics(params)
                    self._on_diagnostics(path, diagnostics)
            return
        request_id = message.get("id")
        if isinstance(request_id, int):
            with self._pending_lock:
                callback = self._pending.pop(request_id, None)
            if callback is not None:
                callback(message.get("result"), message.get("error"))

    def open_document(self, path: str, text: str, language_id: str | None = None) -> None:
        resolved = str(Path(path).resolve())
        uri = Path(resolved).as_uri()
        version = 1
        self._documents[resolved] = (uri, version, text)
        self._notify(
            "textDocument/didOpen",
            {
                "textDocument": {
                    "uri": uri,
                    "languageId": language_id or self.spec.language_id,
                    "version": version,
                    "text": text,
                }
            },
        )

    def change_document(self, path: str, text: str) -> None:
        resolved = str(Path(path).resolve())
        current = self._documents.get(resolved)
        if current is None:
            self.open_document(resolved, text)
            return
        uri, version, _previous = current
        version += 1
        self._documents[resolved] = (uri, version, text)
        self._notify(
            "textDocument/didChange",
            {
                "textDocument": {"uri": uri, "version": version},
                "contentChanges": [{"text": text}],
            },
        )

    def save_document(self, path: str, text: str) -> None:
        resolved = str(Path(path).resolve())
        current = self._documents.get(resolved)
        if current is None:
            return
        uri, _version, _text = current
        self._notify("textDocument/didSave", {"textDocument": {"uri": uri}})

    def close_document(self, path: str) -> None:
        resolved = str(Path(path).resolve())
        current = self._documents.pop(resolved, None)
        if current is not None:
            self._notify(
                "textDocument/didClose", {"textDocument": {"uri": current[0]}}
            )

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        process = self._process
        if process is None:
            return
        with self._write_lock:
            if process.stdin is not None:
                try:
                    body = json.dumps(
                        {"jsonrpc": "2.0", "id": self._next_id, "method": "shutdown"}
                    ).encode("utf-8")
                    process.stdin.write(
                        f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
                    )
                    process.stdin.flush()
                except (BrokenPipeError, OSError):
                    pass
        try:
            process.terminate()
            process.wait(timeout=1.0)
        except Exception:
            with contextlib.suppress(Exception):
                process.kill()


class LspManager:
    """Owns language-server subprocesses and per-file diagnostics."""

    def __init__(
        self,
        *,
        on_diagnostics: Callable[[str, tuple[LspDiagnostic, ...]], None] | None = None,
        resolver: Callable[[Path], LspServerSpec | None] | None = None,
        debounce: float = 0.25,
    ) -> None:
        self._on_diagnostics = on_diagnostics
        self._resolver = resolver or server_for
        self._debounce = max(0.0, debounce)
        self._clients: dict[tuple[str, str], LspClient] = {}
        self._doc_clients: dict[str, LspClient] = {}
        self._diagnostics: dict[str, tuple[LspDiagnostic, ...]] = {}
        self._timers: dict[str, threading.Timer] = {}
        self._pending_text: dict[str, str] = {}
        self._status: dict[str, str] = {}
        self._lock = threading.Lock()

    def open_document(self, path: str, text: str, root: Path) -> None:
        resolved = str(Path(path).resolve())
        if resolved in self._doc_clients:
            self.change_document(resolved, text)
            return
        spec = self._resolver(Path(resolved))
        if spec is None:
            return
        key = (str(root.resolve()), spec.name)
        with self._lock:
            client = self._clients.get(key)
            if client is None or not client.alive:
                client = LspClient(root, spec, on_diagnostics=self._diagnostics_from)
                try:
                    client.start()
                except OSError as exc:
                    self._status[resolved] = t(
                        "LSP {name} 启动失败: {exc}", name=spec.name, exc=exc
                    )
                    return
                self._clients[key] = client
            self._doc_clients[resolved] = client
            self._status[resolved] = f"LSP {spec.name}"
        client.open_document(resolved, text, spec.language_id)

    def change_document(self, path: str, text: str) -> None:
        resolved = str(Path(path).resolve())
        client = self._doc_clients.get(resolved)
        if client is None:
            return
        if self._debounce <= 0:
            client.change_document(resolved, text)
            return
        self._pending_text[resolved] = text
        previous = self._timers.pop(resolved, None)
        if previous is not None:
            previous.cancel()
        timer = threading.Timer(self._debounce, self._flush_change, args=(resolved,))
        timer.daemon = True
        self._timers[resolved] = timer
        timer.start()

    def _flush_change(self, resolved: str) -> None:
        with self._lock:
            self._timers.pop(resolved, None)
            text = self._pending_text.pop(resolved, None)
            client = self._doc_clients.get(resolved)
        if text is not None and client is not None:
            client.change_document(resolved, text)

    def save_document(self, path: str, text: str) -> None:
        resolved = str(Path(path).resolve())
        client = self._doc_clients.get(resolved)
        if client is not None:
            self._flush_change(resolved)
            client.save_document(resolved, text)

    def close_document(self, path: str) -> None:
        resolved = str(Path(path).resolve())
        timer = self._timers.pop(resolved, None)
        if timer is not None:
            timer.cancel()
        self._pending_text.pop(resolved, None)
        client = self._doc_clients.pop(resolved, None)
        self._diagnostics.pop(resolved, None)
        self._status.pop(resolved, None)
        if client is not None:
            client.close_document(resolved)

    def diagnostics(self, path: str) -> tuple[LspDiagnostic, ...]:
        return self._diagnostics.get(str(Path(path).resolve()), ())

    def status(self, path: str) -> str:
        return self._status.get(str(Path(path).resolve()), "")

    def _diagnostics_from(
        self, path: str, diagnostics: tuple[LspDiagnostic, ...]
    ) -> None:
        resolved = str(Path(path).resolve())
        self._diagnostics[resolved] = diagnostics
        callback = self._on_diagnostics
        if callback is not None:
            callback(resolved, diagnostics)

    def close(self) -> None:
        with self._lock:
            timers = list(self._timers.values())
            self._timers.clear()
            clients = list(self._clients.values())
            self._clients.clear()
            self._doc_clients.clear()
        for timer in timers:
            timer.cancel()
        for client in clients:
            client.close()


__all__ = [
    "LspClient",
    "LspDiagnostic",
    "LspManager",
    "LspServerSpec",
    "server_for",
]
