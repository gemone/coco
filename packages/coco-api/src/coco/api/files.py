"""One atomic write and one file digest for the contract's callers.

A single-linked file goes through a sibling temp file and ``os.replace``: a
crash mid-write leaves the previous file intact, and a reader never sees a
truncated one. An existing file keeps its mode, and its owner, group and
extended attributes are copied on a best-effort basis; a new one is 0600, the
temp file's own mode.

A file with more than one hard link is rewritten in place instead: replacing it
would give the written name a new inode and leave every other hard link on the
old bytes. The bytes are staged and fsynced in a sibling temp file first, so a
failure before the target is touched leaves every link's content intact; the
target inode is then overwritten from offset 0 and truncated to the new length.
A failure during that overwrite can still leave partial bytes -- there is no
atomic swap for an inode several names already share -- but that is the trade
taken because other names silently keeping stale content is the worse
inconsistency. The inode, its mode and its metadata all survive.

Text writes are the text's UTF-8 bytes with platform-native line endings: when
``os.linesep`` is not LF, each lone LF is translated to ``os.linesep`` (CRLF on
Windows); an existing CRLF is never doubled and a lone CR is left alone. On
POSIX, where the separator is LF, text bytes are written unchanged.
``atomic_write_bytes`` always writes bytes as given. The digest streams the
bytes in 64 KiB chunks, so a large file costs no memory.
"""

import contextlib
import hashlib
import os
import re
import stat
import tempfile
import threading
import weakref
from pathlib import Path

#: One lock per inode already rewritten in place. Entries vanish once no
#: thread is using them, so the map does not grow for the process's lifetime.
_INODE_LOCKS: weakref.WeakValueDictionary[tuple[int, int], threading.Lock] = (
    weakref.WeakValueDictionary()
)
_INODE_LOCKS_GUARD = threading.Lock()


def _inode_lock(st_dev: int, st_ino: int) -> threading.Lock:
    """The process-wide lock serializing in-place writes to one inode."""
    key = (st_dev, st_ino)
    with _INODE_LOCKS_GUARD:
        lock = _INODE_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _INODE_LOCKS[key] = lock
        return lock


def _preserve_metadata(source: Path, staged: Path, info: os.stat_result) -> None:
    """Copy what a temp-file replace would otherwise lose from ``source``.

    On POSIX this preserves the owner and group via ``os.chown`` (skipped when
    the platform or the process lacks the right), then the mode, then extended
    attributes when the platform has them. A refused or unsupported piece is
    skipped. On Windows mode, owner and xattrs are POSIX concepts: the content
    and the writable bit are best-effort, and a refused ``os.chmod`` is
    skipped rather than failing the write.
    """
    if hasattr(os, "chown"):
        with contextlib.suppress(OSError):
            os.chown(staged, info.st_uid, info.st_gid)
    # After chown, which may clear setuid/setgid bits on some systems.
    if os.name == "nt":
        with contextlib.suppress(OSError):
            staged.chmod(stat.S_IMODE(info.st_mode))
    else:
        staged.chmod(stat.S_IMODE(info.st_mode))
    if all(hasattr(os, name) for name in ("listxattr", "getxattr", "setxattr")):
        try:
            names = os.listxattr(source)
        except OSError:
            return
        for name in names:
            with contextlib.suppress(OSError):
                os.setxattr(staged, name, os.getxattr(source, name))


def _overwrite_inode(path: Path, data: bytes, info: os.stat_result) -> None:
    """Overwrite ``path``'s own inode from offset 0 and truncate it to length.

    The target is opened without following a symlink and its identity is
    checked against the stat ``info`` taken earlier; a target swapped in
    between is refused rather than written. The caller holds the inode's lock.
    """
    flags = (
        os.O_WRONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_BINARY", 0)
    )
    fd = os.open(path, flags)
    try:
        opened = os.fstat(fd)
        if (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino):
            raise OSError(f"{path}: inode changed during in-place write")
        os.lseek(fd, 0, os.SEEK_SET)
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view):]
        os.ftruncate(fd, len(data))
        os.fsync(fd)
    finally:
        os.close(fd)


def _rewrite_in_place(path: Path, data: bytes, info: os.stat_result) -> None:
    """Rewrite a multiply-linked file through its own inode.

    Every hard link shares the inode, so a temp file plus ``os.replace`` would
    move the written name to a new inode and leave the other names holding the
    old bytes. The bytes are staged and fsynced in a sibling temp file first,
    so a failure while staging -- a full disk, say -- leaves the target and
    every link untouched. The target is then overwritten under the inode's
    lock, so two callers cannot interleave their bytes.

    A failure during the overwrite can leave partial content; there is no
    atomic swap for an inode several names already share.
    """
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as staged:
            staged.write(data)
            staged.flush()
            os.fsync(staged.fileno())
        lock = _inode_lock(info.st_dev, info.st_ino)
        with lock:
            _overwrite_inode(path, data, info)
    finally:
        with contextlib.suppress(OSError):
            Path(tmp).unlink()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path``, keeping a multiply-linked file's identity.

    Parent directories are created. An existing file keeps its mode, owner,
    group and extended attributes (best-effort for the last three); a new one
    is 0600.

    A single-linked file is replaced atomically through a sibling temp file, so
    a crash mid-write leaves the previous file intact. A file with more than
    one hard link is rewritten in place instead, so every link sees the new
    bytes: the data is staged and fsynced in a sibling temp file first, then
    the target inode is overwritten from offset 0 and truncated. A failure
    before that overwrite starts leaves the old content in place; a failure
    during it may leave partial content. Writes to one inode are serialized
    within the process, and a target whose inode changed since it was inspected
    is refused. Any stale temp file is removed before the exception propagates.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        existing = path.stat()
    except OSError:
        existing = None
    if (
        existing is not None
        and stat.S_ISREG(existing.st_mode)
        and existing.st_nlink > 1
    ):
        _rewrite_in_place(path, data, existing)
        return
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        if existing is not None:
            _preserve_metadata(path, Path(tmp), existing)
        Path(tmp).replace(path)
    except BaseException:
        with contextlib.suppress(OSError):
            Path(tmp).unlink()
        raise


def _platform_newlines(text: str, linesep: str | None = None) -> str:
    """Rewrite lone LF line endings in ``text`` as ``linesep``.

    ``linesep`` defaults to the module's :data:`os.linesep`. Existing CRLF
    endings are never doubled and a lone CR is left unchanged. When the
    separator is LF, ``text`` is returned unchanged.
    """
    separator = os.linesep if linesep is None else linesep
    if separator == "\n":
        return text
    return re.sub(r"(?<!\r)\n", lambda _match: separator, text)


def atomic_write(path: Path, data: str) -> None:
    """Write ``data`` to ``path`` as UTF-8 with platform-native line endings.

    When ``os.linesep`` is not LF, lone LF endings are translated to it (CRLF
    on Windows); an existing CRLF is not doubled and a lone CR stays CR. On
    POSIX, where the separator is LF, the text's bytes are written unchanged.

    Parent directories are created. An existing file keeps its mode, owner,
    group and extended attributes (best-effort for the last three); a new one
    is 0600. The two write paths and their durability guarantees are those of
    :func:`atomic_write_bytes`.
    """
    atomic_write_bytes(path, _platform_newlines(data).encode("utf-8"))


def file_digest(path: Path, *, length: int | None = None) -> str:
    """The sha256 hex of the file's bytes, streamed in 64 KiB chunks.

    ``length`` truncates the hex when given, for the short handle a read names.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    full = digest.hexdigest()
    return full if length is None else full[:length]
