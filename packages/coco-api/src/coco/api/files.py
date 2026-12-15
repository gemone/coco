"""One atomic write and one file digest for the contract's callers.

A write goes through a sibling temp file and ``os.replace``: a crash mid-write
leaves the previous file intact, and a reader never sees a truncated one. An
existing file keeps its mode; a new one is 0600, the temp file's own mode. The
digest streams the bytes in 64 KiB chunks, so a large file costs no memory.
"""

import contextlib
import hashlib
import os
import stat
import tempfile
from pathlib import Path


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` through a sibling temp file.

    Parent directories are created. An existing file keeps its mode; a new one
    is 0600. A failure removes the temp file before the exception propagates.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        if path.exists():
            Path(tmp).chmod(stat.S_IMODE(path.stat().st_mode))
        Path(tmp).replace(path)
    except BaseException:
        with contextlib.suppress(OSError):
            Path(tmp).unlink()
        raise


def atomic_write(path: Path, data: str) -> None:
    """Write ``data`` to ``path`` as UTF-8 through a sibling temp file.

    Parent directories are created. An existing file keeps its mode; a new one
    is 0600. A failure removes the temp file before the exception propagates.
    """
    atomic_write_bytes(path, data.encode("utf-8"))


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
