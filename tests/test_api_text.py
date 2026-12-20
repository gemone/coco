"""The contract's text helpers: clip budgets, digests, atomic writes."""

import hashlib
import os
import stat
import threading
import time
from pathlib import Path

import pytest
from coco.api.files import (
    _platform_newlines,
    atomic_write,
    atomic_write_bytes,
    file_digest,
)
from coco.api.text import clip, digest

POSIX_MODES = pytest.mark.skipif(
    os.name == "nt", reason="POSIX file modes are not meaningful on Windows"
)
NEEDS_CHOWN = pytest.mark.skipif(
    os.name == "nt" or not hasattr(os, "chown"),
    reason="owner/group preservation uses POSIX os.chown",
)


def link_or_skip(source: Path, destination: Path) -> None:
    """Create a hard link, or skip when the platform cannot."""
    if not hasattr(os, "link"):
        pytest.skip("hard links are not supported on this platform")
    try:
        os.link(source, destination)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"hard links are unusable here: {exc}")


def test_clip_leaves_short_and_equal_text_alone():
    """Text at or under the width is returned unchanged."""
    assert clip("abc", 5) == "abc"
    assert clip("abcde", 5) == "abcde"


def test_clip_counts_the_marker_inside_the_width():
    """A cut keeps ``width - len(marker)`` characters and ends with the marker."""
    clipped = clip("abcdef", 5)
    assert clipped == "abcd…"
    assert len(clipped) == 5


def test_clip_uses_the_given_marker():
    """A custom marker keeps its own length out of the kept characters."""
    assert clip("abcdef", 5, marker="...") == "ab..."


def test_clip_degenerates_to_the_marker_when_the_width_is_too_small():
    """A width no larger than the marker yields the marker alone."""
    assert clip("abcdef", 1, marker="...") == "..."
    assert clip("ab", 0) == "…"


def test_digest_is_the_utf8_sha256_hex():
    """The digest is the full sha256 of the text's UTF-8 bytes."""
    assert digest("") == hashlib.sha256(b"").hexdigest()
    assert digest("héllo") == hashlib.sha256("héllo".encode()).hexdigest()


def test_digest_truncates_to_length_digits():
    """``length`` keeps that many leading hex digits."""
    full = hashlib.sha256(b"content").hexdigest()
    assert digest("content", length=16) == full[:16]
    assert digest("content", length=8) == full[:8]


def test_atomic_write_creates_parents_and_writes_utf8(tmp_path: Path):
    """A missing parent chain is created and the text lands as UTF-8."""
    target = tmp_path / "nested" / "deep" / "file.yaml"
    atomic_write(target, "clé: valeur\n")
    assert target.read_text(encoding="utf-8") == "clé: valeur\n"


def test_atomic_write_overwrite_leaves_no_stale_content(tmp_path: Path):
    """A shorter rewrite replaces the whole file, never a prefix of it."""
    target = tmp_path / "file.yaml"
    target.write_text("a much longer previous body\n", encoding="utf-8")
    atomic_write(target, "new\n")
    assert target.read_text(encoding="utf-8") == "new\n"


@POSIX_MODES
def test_atomic_write_keeps_an_existing_files_mode(tmp_path: Path):
    """The rewritten file keeps the mode it already had."""
    target = tmp_path / "file.yaml"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o640)
    atomic_write(target, "new\n")
    assert stat.S_IMODE(target.stat().st_mode) == 0o640


@POSIX_MODES
def test_atomic_write_creates_a_private_file(tmp_path: Path):
    """A new file is 0600."""
    target = tmp_path / "file.yaml"
    atomic_write(target, "secret\n")
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_platform_newlines_translates_lone_lf_and_keeps_crlf_and_cr():
    """The helper converts lone LF to the requested separator only."""
    assert _platform_newlines("a\nb\r\nc\rd\ne", "\r\n") == "a\r\nb\r\nc\rd\r\ne"
    assert _platform_newlines("a\nb\r\nc\rd\ne", "\n") == "a\nb\r\nc\rd\ne"


def test_atomic_write_uses_platform_native_line_endings_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """When the platform separator is CRLF, lone LF is converted once."""
    monkeypatch.setattr(os, "linesep", "\r\n")
    target = tmp_path / "file.yaml"
    atomic_write(target, "a\nb\r\nc\rd\n")
    assert target.read_bytes() == b"a\r\nb\r\nc\rd\r\n"


def test_atomic_write_keeps_lf_on_posix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The POSIX separator leaves LF, existing CRLF and lone CR untouched."""
    monkeypatch.setattr(os, "linesep", "\n")
    target = tmp_path / "file.yaml"
    atomic_write(target, "a\nb\r\nc\rd\n")
    assert target.read_bytes() == b"a\nb\r\nc\rd\n"


def test_atomic_write_stages_bytes_without_line_ending_translation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The staged file is opened in binary mode, so the platform policy is
    applied once by the text helper and not again by text-mode translation.

    A text-mode handle on Windows would rewrite every LF as CRLF a second time;
    asserting the mode catches that regression even on a Linux test run. The
    bytes check matches the active platform line-ending policy, mixed endings
    included.
    """
    modes: list[str] = []
    real_fdopen = os.fdopen

    def fdopen(fd, mode="r", *args, **kwargs):
        modes.append(mode)
        return real_fdopen(fd, mode, *args, **kwargs)

    monkeypatch.setattr(os, "fdopen", fdopen)
    target = tmp_path / "file.yaml"
    atomic_write(target, "a\r\nb\n")

    assert modes, "the write stages its bytes through os.fdopen"
    assert all("b" in mode and "t" not in mode for mode in modes)
    assert target.read_bytes() == _platform_newlines("a\r\nb\n").encode("utf-8")


@NEEDS_CHOWN
def test_atomic_write_copies_owner_and_group_when_allowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The staged file is chowned to the ids the target had before the write."""
    target = tmp_path / "file.yaml"
    target.write_text("old\n", encoding="utf-8")
    before = target.stat()
    seen: list[tuple[str, int, int]] = []

    def chown(path: str | os.PathLike[str], uid: int, gid: int) -> None:
        seen.append((os.fspath(path), uid, gid))

    monkeypatch.setattr(os, "chown", chown, raising=False)
    atomic_write(target, "new\n")

    assert len(seen) == 1
    staged, uid, gid = seen[0]
    assert Path(staged).name.startswith(f".{target.name}.")
    assert (uid, gid) == (before.st_uid, before.st_gid)
    assert target.read_text(encoding="utf-8") == "new\n"


@NEEDS_CHOWN
def test_atomic_write_survives_a_refused_chown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Owner preservation is best-effort: a refused chown still lands the bytes."""
    target = tmp_path / "file.yaml"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o640)

    def refuse(path, uid: int, gid: int) -> None:
        raise PermissionError("chown refused")

    monkeypatch.setattr(os, "chown", refuse, raising=False)
    atomic_write(target, "new\n")

    assert target.read_text(encoding="utf-8") == "new\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o640


def test_atomic_write_copies_extended_attributes_when_supported(tmp_path: Path):
    """A user xattr on the existing file survives the replace."""
    if not all(hasattr(os, name) for name in ("listxattr", "getxattr", "setxattr")):
        pytest.skip("extended attributes are not supported on this platform")
    target = tmp_path / "file.yaml"
    target.write_text("old\n", encoding="utf-8")
    try:
        os.setxattr(target, "user.coco-test", b"kept")
    except OSError as exc:
        pytest.skip(f"extended attributes are unusable here: {exc}")

    atomic_write(target, "new\n")

    assert os.getxattr(target, "user.coco-test") == b"kept"


def test_atomic_write_bytes_keeps_hardlinks_on_one_inode(tmp_path: Path):
    """A multiply-linked file is rewritten in place: both names see the bytes."""
    first = tmp_path / "a.txt"
    first.write_bytes(b"old\n")
    if os.name != "nt":
        first.chmod(0o640)
    second = tmp_path / "b.txt"
    link_or_skip(first, second)
    inode = first.stat().st_ino

    atomic_write_bytes(first, b"new\n")

    assert first.read_bytes() == b"new\n"
    assert second.read_bytes() == b"new\n", "the other hard link sees the write"
    assert first.stat().st_ino == inode
    assert second.stat().st_ino == inode
    assert first.stat().st_nlink == 2
    if os.name != "nt":
        assert stat.S_IMODE(first.stat().st_mode) == 0o640


def test_atomic_write_bytes_rewrites_each_hardlink_name_in_sequence(tmp_path: Path):
    """Writing through either name keeps both in step and truncates old tails."""
    first = tmp_path / "a.txt"
    first.write_bytes(b"start\n")
    second = tmp_path / "b.txt"
    link_or_skip(first, second)
    inode = first.stat().st_ino

    atomic_write_bytes(first, b"a longer first body\n")
    assert second.read_bytes() == b"a longer first body\n"

    atomic_write_bytes(second, b"short\n")
    assert first.read_bytes() == b"short\n"
    assert first.stat().st_ino == inode
    assert second.stat().st_ino == inode


def test_atomic_write_bytes_leaves_a_hardlinked_file_whole_when_staging_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A failure while staging bytes never touches the target inode."""
    first = tmp_path / "a.txt"
    first.write_bytes(b"old body\n")
    second = tmp_path / "b.txt"
    link_or_skip(first, second)

    def refuse(fd: int) -> None:
        raise OSError("fsync refused")

    monkeypatch.setattr(os, "fsync", refuse)
    with pytest.raises(OSError, match="fsync refused"):
        atomic_write_bytes(first, b"new body\n")

    assert first.read_bytes() == b"old body\n"
    assert second.read_bytes() == b"old body\n"
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


def test_atomic_write_bytes_refuses_an_inode_swapped_before_the_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The in-place branch rechecks identity after opening and writes nothing."""
    first = tmp_path / "a.txt"
    first.write_bytes(b"old\n")
    second = tmp_path / "b.txt"
    link_or_skip(first, second)
    other = tmp_path / "other.txt"
    other.write_bytes(b"other\n")

    real_open = os.open

    def open_other(path, flags, *args, **kwargs):
        if os.fspath(path) == os.fspath(first):
            if hasattr(os, "O_NOFOLLOW"):
                assert flags & os.O_NOFOLLOW
            return real_open(other, flags, *args, **kwargs)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", open_other)
    with pytest.raises(OSError, match="inode changed"):
        atomic_write_bytes(first, b"new\n")

    assert first.read_bytes() == b"old\n"
    assert second.read_bytes() == b"old\n"
    assert other.read_bytes() == b"other\n"
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


def test_atomic_write_bytes_serializes_concurrent_in_place_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Two names racing on one inode never interleave their bytes."""
    first = tmp_path / "a.txt"
    first.write_bytes(b"old\n")
    second = tmp_path / "b.txt"
    link_or_skip(first, second)
    inode = first.stat().st_ino

    payloads = {"a": b"A" * 200_000, "b": b"B" * 200_000}
    real_write = os.write
    chunks: list[str] = []

    def chunked(fd: int, data) -> int:
        chunks.append(threading.current_thread().name)
        time.sleep(0.001)
        return real_write(fd, bytes(data[:16_384]))

    monkeypatch.setattr(os, "write", chunked)
    start = threading.Barrier(3)

    def write(path: Path, payload: bytes) -> None:
        start.wait()
        atomic_write_bytes(path, payload)

    threads = [
        threading.Thread(target=write, args=(first, payloads["a"]), name="a"),
        threading.Thread(target=write, args=(second, payloads["b"]), name="b"),
    ]
    for thread in threads:
        thread.start()
    start.wait()
    for thread in threads:
        thread.join()

    final = first.read_bytes()
    assert final == second.read_bytes()
    assert final in payloads.values(), "the result is one whole payload"
    assert first.stat().st_ino == inode
    runs = [
        name
        for index, name in enumerate(chunks)
        if index == 0 or chunks[index - 1] != name
    ]
    assert len(runs) == 2, f"in-place writes interleaved: {runs}"
    assert set(runs) == {"a", "b"}
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


def test_atomic_write_bytes_replaces_a_single_link_file(tmp_path: Path):
    """The ordinary path still lands a fresh inode through ``os.replace``."""
    target = tmp_path / "a.txt"
    target.write_bytes(b"old\n")
    inode = target.stat().st_ino

    atomic_write_bytes(target, b"new\n")

    assert target.read_bytes() == b"new\n"
    assert target.stat().st_ino != inode


def test_atomic_write_removes_the_temp_file_when_it_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The staged temp file is cleaned up before the failure propagates."""

    def refuse(self: Path, target: Path) -> Path:
        raise OSError("replace refused")

    monkeypatch.setattr(Path, "replace", refuse)
    with pytest.raises(OSError, match="replace refused"):
        atomic_write(tmp_path / "file.yaml", "data\n")
    assert list(tmp_path.iterdir()) == []


def test_file_digest_matches_hashlib_and_truncates(tmp_path: Path):
    """The streamed file digest equals hashlib's, full and truncated."""
    payload = b"abc" * 40_000
    target = tmp_path / "blob.bin"
    target.write_bytes(payload)
    full = hashlib.sha256(payload).hexdigest()
    assert file_digest(target) == full
    assert file_digest(target, length=16) == full[:16]
