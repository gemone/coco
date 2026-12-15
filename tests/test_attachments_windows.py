"""Windows attachment paths and clipboard: drive/UNC tokens, binary paste
files, platform clipboard probes, and pipe reads that never call select.

Windows behavior is exercised on any host by patching the module's
``_WINDOWS`` flag, a fake clipboard process, and recorded command calls.
POSIX tokenization and probe order stay pinned alongside it.
"""

import base64
import os
import select
import time
from pathlib import Path
from typing import Any

import pytest
from coco.api.models import ImagePart
from coco.agent import attachments

#: Minimal PNG carrying both a CRLF and the 0x1a byte the text-mode layer
#: would rewrite on Windows; the paste must keep them byte-for-byte.
PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\r\n\x1a" + b"\x00" * 4


class _StdoutStream:
    """A pipe read end, so ``os.read`` drains ``payload``."""

    def __init__(self, payload: bytes) -> None:
        read_fd, write_fd = os.pipe()
        try:
            os.write(write_fd, payload)
        finally:
            os.close(write_fd)
        self._read_fd = read_fd

    def fileno(self) -> int:
        return self._read_fd

    def close(self) -> None:
        if self._read_fd >= 0:
            os.close(self._read_fd)
            self._read_fd = -1


class _FakePopen:
    """The minimal process surface ``_clipboard_bytes`` drains and reaps."""

    def __init__(self, payload: bytes, returncode: int) -> None:
        self.stdout = _StdoutStream(payload)
        self.returncode = returncode
        self.killed = False

    def poll(self) -> int | None:
        return self.returncode

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        return self.returncode


def _fake_popen(
    records: list[tuple[tuple[str, ...], dict[str, Any]]],
    payload: bytes = PNG_BYTES,
    returncode: int = 0,
):
    def make(command: tuple[str, ...], **kwargs: Any) -> _FakePopen:
        records.append((command, kwargs))
        return _FakePopen(payload, returncode)

    return make


def _record_read(calls: list[str]):
    def read(path: Path) -> tuple[bytes, str]:
        calls.append(str(path))
        return PNG_BYTES, "image/png"

    return read


def test_windows_tokens_keep_drive_unc_and_quoted_paths(monkeypatch):
    monkeypatch.setattr(attachments, "_WINDOWS", True)

    assert attachments._tokens(r"look @C:\Users\me\shot.png") == [
        "look",
        r"@C:\Users\me\shot.png",
    ]
    assert attachments._tokens(r'look @"C:\a b\x.png"') == ["look", r'@"C:\a b\x.png"']
    assert attachments._tokens(r"look 'C:\a b\x.png'") == ["look", r"'C:\a b\x.png'"]
    assert attachments._tokens(r"see @\\server\share\x.png") == [
        "see",
        r"@\\server\share\x.png",
    ]
    # An apostrophe in prose is not a quote opener.
    assert attachments._tokens(r"don't @D:\pics\shot.png") == [
        "don't",
        r"@D:\pics\shot.png",
    ]


def test_posix_tokens_keep_shell_quoting_and_fallback(monkeypatch):
    monkeypatch.setattr(attachments, "_WINDOWS", False)

    assert attachments._tokens('look @"/a b/x.png"') == ["look", "@/a b/x.png"]
    assert attachments._tokens("don't") == ["don't"]
    assert attachments._tokens('  spaced   words ') == ["spaced", "words"]


def test_windows_parse_reads_quoted_drive_and_unc_paths(monkeypatch):
    monkeypatch.setattr(attachments, "_WINDOWS", True)
    calls: list[str] = []
    monkeypatch.setattr(attachments, "_read", _record_read(calls))

    cases = [
        (r"look @C:\Users\me\shot.png", r"C:\Users\me\shot.png"),
        (r'look @"C:\a b\x.png"', r"C:\a b\x.png"),
        (r"look @'C:\a b\x.png'", r"C:\a b\x.png"),
        (r"see @\\server\share\x.png", r"\\server\share\x.png"),
    ]
    for line, expected in cases:
        text, images = attachments.parse(line)
        assert text == line, "the line itself is never rewritten"
        assert [image.media_type for image in images] == ["image/png"]
        assert calls[-1] == expected


def test_windows_parse_recognizes_bare_drive_and_unc_paths(monkeypatch):
    monkeypatch.setattr(attachments, "_WINDOWS", True)
    calls: list[str] = []
    monkeypatch.setattr(attachments, "_read", _record_read(calls))
    monkeypatch.setattr(attachments.Path, "is_file", lambda _self: True)

    for token in (
        r"C:\Users\me\shot.png",
        r"\\server\share\shot.png",
        r"D:shot.png",
    ):
        line = f"see {token}"
        text, images = attachments.parse(line)
        assert text == line
        assert [image.media_type for image in images] == ["image/png"]
        assert calls[-1] == token

    # A bare prose token without a path shape is never read as an attachment.
    assert attachments.parse("plain prose")[1] == ()
    assert len(calls) == 3


def test_materialize_requests_binary_open_and_keeps_crlf_and_0x1a(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    monkeypatch.setattr("os.O_BINARY", 0x8000, raising=False)
    real_open = os.open
    seen_flags: list[int] = []

    def recording_open(path: Any, flags: int, mode: int = 0o777, *args: Any, **kwargs: Any) -> int:
        seen_flags.append(flags)
        return real_open(path, flags, mode, *args, **kwargs)

    monkeypatch.setattr("os.open", recording_open)
    image = ImagePart(
        media_type="image/png",
        data=base64.b64encode(PNG_BYTES).decode("ascii"),
        name="clip.png",
    )

    written = attachments.materialize(image)

    assert seen_flags and seen_flags[0] & 0x8000
    assert written.read_bytes() == PNG_BYTES


def test_windows_paste_dir_uses_localappdata_without_posix_uid(tmp_path, monkeypatch):
    monkeypatch.setattr(attachments, "_WINDOWS", True)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    def forbidden() -> int:
        raise AssertionError("os.getuid must not be called on Windows")

    monkeypatch.setattr(attachments.os, "getuid", forbidden, raising=False)
    directory = attachments._paste_dir()
    assert directory == tmp_path / "coco-paste"
    assert directory.is_dir()


def test_windows_paste_dir_falls_back_to_user_temp(tmp_path, monkeypatch):
    monkeypatch.setattr(attachments, "_WINDOWS", True)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))

    directory = attachments._paste_dir()
    assert directory == tmp_path / "coco-paste"
    assert directory.is_dir()


def test_clipboard_commands_are_platform_ordered(monkeypatch):
    monkeypatch.setattr(attachments, "_WINDOWS", True)
    windows = attachments._clipboard_commands()
    assert [tool for tool, _ in windows] == ["powershell"]
    tool, command = windows[0]
    assert tool == "powershell"
    assert command[0] == "powershell"
    assert "-STA" in command
    assert "-Command" in command
    script = command[command.index("-Command") + 1]
    assert "[System.Windows.Forms.Clipboard]::GetImage()" in script
    assert "[System.Drawing.Imaging.ImageFormat]::Png" in script

    monkeypatch.setattr(attachments, "_WINDOWS", False)
    posix = attachments._clipboard_commands()
    assert [tool for tool, _ in posix] == ["wl-paste", "xclip", "pngpaste"]
    assert posix[0][1] == ("wl-paste", "--type", "image/png")
    assert posix[1][1] == ("xclip", "-selection", "clipboard", "-t", "image/png", "-o")
    assert posix[2][1] == ("pngpaste", "-")


def test_windows_clipboard_uses_powershell_sta(monkeypatch):
    monkeypatch.setattr(attachments, "_WINDOWS", True)
    monkeypatch.setattr(attachments.shutil, "which", lambda tool: f"C:/bin/{tool}.exe")
    records: list[tuple[tuple[str, ...], dict[str, Any]]] = []
    monkeypatch.setattr(attachments.subprocess, "Popen", _fake_popen(records))

    image = attachments.clipboard_image(2.0)

    assert image.media_type == "image/png"
    assert image.name == "clipboard.png"
    assert base64.b64decode(image.data) == PNG_BYTES
    [(command, kwargs)] = records
    assert command == attachments._CLIPBOARD_COMMANDS[0][1]
    assert "-STA" in command
    assert kwargs["shell"] is False


def test_posix_clipboard_keeps_wl_xclip_pngpaste_order(monkeypatch):
    monkeypatch.setattr(attachments, "_WINDOWS", False)
    available = {"xclip"}
    monkeypatch.setattr(
        attachments.shutil, "which", lambda tool: f"/usr/bin/{tool}" if tool in available else None
    )
    records: list[tuple[tuple[str, ...], dict[str, Any]]] = []
    monkeypatch.setattr(attachments.subprocess, "Popen", _fake_popen(records))

    image = attachments.clipboard_image(2.0)

    assert image.media_type == "image/png"
    [(command, kwargs)] = records
    assert command == ("xclip", "-selection", "clipboard", "-t", "image/png", "-o")
    assert kwargs["shell"] is False


def test_clipboard_no_tool_names_the_platform_probes(monkeypatch):
    monkeypatch.setattr(attachments, "_WINDOWS", True)
    monkeypatch.setattr(attachments.shutil, "which", lambda _tool: None)

    with pytest.raises(attachments.AttachmentError, match="tried powershell"):
        attachments.clipboard_image(1.0)


def test_clipboard_popen_oserror_becomes_attachment_error(monkeypatch):
    monkeypatch.setattr(attachments, "_WINDOWS", True)
    monkeypatch.setattr(attachments.shutil, "which", lambda tool: tool)

    def failing_popen(command: Any, **kwargs: Any) -> None:
        raise OSError("cannot spawn clipboard tool")

    monkeypatch.setattr(attachments.subprocess, "Popen", failing_popen)
    with pytest.raises(attachments.AttachmentError, match="no image on the clipboard"):
        attachments.clipboard_image(1.0)


def test_pipe_read_uses_reader_thread_not_select(monkeypatch):
    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("select.select must not be used to read a pipe")

    monkeypatch.setattr(select, "select", forbidden)
    records: list[tuple[tuple[str, ...], dict[str, Any]]] = []
    monkeypatch.setattr(attachments.subprocess, "Popen", _fake_popen(records))

    data = attachments._clipboard_bytes(("tool",), time.monotonic() + 5.0)

    assert data == PNG_BYTES
    assert len(records) == 1
