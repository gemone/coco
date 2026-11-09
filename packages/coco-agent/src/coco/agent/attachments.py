"""Attachment parsing for the chat drive: image paths in a line, in one image.

A line may name images two ways: ``@path`` is an explicit attachment request,
and a bare token containing ``/`` is attached when it resolves to an existing
image file -- prose like ``and/or`` stays prose. The text itself is never
rewritten: the model sees the path and the image together.

Only the four formats the wire adapters map (PNG, JPEG, GIF, WebP) are
accepted, and the type comes from the bytes, never the extension. The caps
match the providers' own limits: 5 MiB per image, 8 images and 20 MiB of raw
bytes per line.
"""

import base64
import contextlib
import hashlib
import os
import select
import shlex
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from coco.api.models import ImagePart

#: Per-image raw-byte cap, the provider-side limit for one inline image.
_IMAGE_LIMIT = 5 * 1024 * 1024

#: Raw-byte cap for every image one line names together.
_INPUT_LIMIT = 20 * 1024 * 1024

#: How many images one line may name.
_MAX_IMAGES = 8

#: How long a clipboard probe may take before the tool is given up on.
_CLIPBOARD_TIMEOUT = 5.0

#: Magic bytes, longest first where one is a prefix of another (GIF87a/GIF89a
#: share nothing with the others, so order only matters for WebP's RIFF check).
_MAGIC = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)

_EXTENSIONS = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/gif": "gif",
    "image/webp": "webp",
}


class AttachmentError(ValueError):
    """An input cannot be turned into an image attachment."""


def _sniff(head: bytes) -> str | None:
    """The media type the leading bytes carry, or None for anything else."""
    for magic, media_type in _MAGIC:
        if head.startswith(magic):
            return media_type
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    return None


def _read(path: Path) -> tuple[bytes, str] | None:
    """One file's bytes and sniffed media type; None when it is not an image.

    A missing, unreadable or oversized file raises: the caller asked for that
    path, and silently dropping it would hide the mistake.
    """
    if not path.is_file():
        raise AttachmentError(f"no such file: {path}")
    try:
        with path.open("rb") as handle:
            head = handle.read(12)
            media_type = _sniff(head)
            if media_type is None:
                return None
            if path.stat().st_size > _IMAGE_LIMIT:
                raise AttachmentError(f"image is larger than 5 MiB: {path}")
            data = head + handle.read()
    except OSError as exc:
        raise AttachmentError(f"cannot read {path}: {exc}") from exc
    if len(data) > _IMAGE_LIMIT:
        raise AttachmentError(f"image is larger than 5 MiB: {path}")
    return data, media_type


def _part(path: Path, data: bytes, media_type: str) -> ImagePart:
    """One inline image part: base64 payload, sniffed type, display name."""
    return ImagePart(
        media_type=media_type,
        data=base64.b64encode(data).decode("ascii"),
        name=path.name,
    )


def load_image(path: Path) -> ImagePart:
    """One image file as an ``ImagePart``; rejects anything but PNG/JPEG/GIF/WebP."""
    found = _read(path)
    if found is None:
        raise AttachmentError(f"not a supported image (png, jpeg, gif, webp): {path}")
    data, media_type = found
    return _part(path, data, media_type)


def _unquote(token: str) -> str:
    """A token with one matching pair of surrounding single or double quotes
    removed; anything else is returned unchanged."""
    if len(token) >= 2 and token[0] == token[-1] and token[0] in "'\"":
        return token[1:-1]
    return token


def _tokens(text: str) -> list[str]:
    """Whitespace-separated tokens, honouring quotes around a path.

    ``shlex`` splits ``look @"/a b/shot.png"`` into one path token; text that
    is not shell-balanced (an apostrophe in prose) falls back to plain
    whitespace splitting rather than failing the line.
    """
    try:
        return shlex.split(text)
    except ValueError:
        return text.split()


def parse(text: str) -> tuple[str, tuple[ImagePart, ...]]:
    """The line and the images it names, in order; the text is unchanged.

    Slash commands are never parsed: a line whose first non-space character is
    ``/`` is a command, so ``/model a/b`` names no image. An explicit
    ``@path`` must resolve to a supported image -- a typo is reported, not
    silently dropped. A bare path token only attaches when it is an existing
    image file; everything else stays plain text.
    """
    if text.lstrip().startswith("/"):
        return text, ()
    images: list[ImagePart] = []
    total = 0
    for token in _tokens(text):
        token = _unquote(token)
        explicit = token.startswith("@")
        candidate = token[1:] if explicit else token
        if not candidate:
            continue
        if not explicit and "/" not in candidate:
            continue
        path = Path(candidate).expanduser()
        if explicit:
            # An explicit attachment request must resolve: a typo is reported,
            # not silently dropped. The read comes first so its error wins
            # over the count cap.
            found = _read(path)
            if found is None:
                raise AttachmentError(f"not a supported image (png, jpeg, gif, webp): {path}")
        else:
            # A bare path is opportunistic: prose mentioning an oversized or
            # unreadable image stays prose instead of failing the message.
            if not path.is_file():
                continue
            try:
                found = _read(path)
            except AttachmentError:
                continue
            if found is None:
                continue
        if len(images) >= _MAX_IMAGES:
            raise AttachmentError(f"too many images: at most {_MAX_IMAGES} per message")
        data, media_type = found
        total += len(data)
        if total > _INPUT_LIMIT:
            raise AttachmentError("images are over the 20 MiB per-message limit")
        images.append(_part(path, data, media_type))
    return text, tuple(images)


def _digest_file(path: Path) -> str:
    """The sha256 of a file's bytes, streamed so a large file costs no memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _paste_dir() -> Path:
    """The paste directory: per-user and private, so another account cannot
    pre-plant a file whose name the content hash makes predictable. A
    directory another user pre-created is refused rather than reused."""
    user = os.getuid() if hasattr(os, "getuid") else 0
    directory = Path(tempfile.gettempdir()) / f"coco-paste-{user}"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if hasattr(os, "getuid") and directory.stat().st_uid != os.getuid():
        raise OSError(f"paste directory is owned by another user: {directory}")
    with contextlib.suppress(OSError):
        directory.chmod(0o700)
    return directory


def materialize(image: ImagePart) -> Path:
    """Write an inline image under the temp dir and return its path.

    The clipboard carries bytes while the input line carries paths, so a
    pasted image becomes a file first and joins the line as ``@path``. The
    name is the content hash, so pasting the same image twice reuses one file.
    The file is created exclusively and without following a symlink; a
    pre-existing name is reused only when it is a regular file with the same
    bytes, so a planted name cannot redirect what is sent. Only the four
    formats :func:`load_image` accepts are written.
    """
    try:
        raw = base64.b64decode(image.data, validate=True)
    except ValueError as exc:
        raise AttachmentError(f"cannot decode {image.name or 'the image'}: {exc}") from exc
    extension = _EXTENSIONS.get(image.media_type) or _EXTENSIONS.get(_sniff(raw) or "")
    if extension is None:
        raise AttachmentError(f"not a supported image (png, jpeg, gif, webp): {image.name or 'clipboard'}")
    digest = hashlib.sha256(raw).hexdigest()
    try:
        directory = _paste_dir()
    except OSError as exc:
        raise AttachmentError(f"cannot create the paste directory: {exc}") from exc
    path = directory / f"coco-paste-{digest}.{extension}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(path, flags, 0o600)
    except FileExistsError:
        try:
            matches = not path.is_symlink() and path.is_file() and _digest_file(path) == digest
        except OSError as exc:
            raise AttachmentError(f"cannot verify the existing paste {path}: {exc}") from exc
        if not matches:
            raise AttachmentError(f"refusing a pre-existing paste path: {path}") from None
        return path
    except OSError as exc:
        raise AttachmentError(f"cannot write {path}: {exc}") from exc
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
    except OSError as exc:
        with contextlib.suppress(OSError):
            path.unlink()
        raise AttachmentError(f"cannot write {path}: {exc}") from exc
    return path


def _clipboard_bytes(command: tuple[str, ...], deadline: float) -> bytes | None:
    """One clipboard tool's stdout, capped at the per-image limit and read
    before ``deadline``.

    The pipe is read here rather than by ``subprocess.run(capture_output=True)``
    so a hostile clipboard publishing an unbounded ``image/png`` payload costs
    at most the cap in memory; the tool is killed as soon as the cap is
    crossed. ``None`` means no usable output: a missing tool, a non-zero exit,
    an over-cap payload, or the deadline passing.
    """
    try:
        proc = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, shell=False
        )
    except OSError:
        return None
    assert proc.stdout is not None
    chunks: list[bytes] = []
    size = 0
    try:
        while size <= _IMAGE_LIMIT:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            ready, _, _ = select.select([proc.stdout], [], [], remaining)
            if not ready:
                return None
            chunk = os.read(proc.stdout.fileno(), min(65536, _IMAGE_LIMIT + 1 - size))
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
        if size > _IMAGE_LIMIT:
            return None
        try:
            proc.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            return None
        return b"".join(chunks) if proc.returncode == 0 else None
    finally:
        if proc.poll() is None:
            proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=1.0)
        proc.stdout.close()


def clipboard_image(total_timeout: float | None = None) -> ImagePart:
    """The clipboard's image as an ``ImagePart``.

    Probes the platform tools in turn -- ``wl-paste`` on Wayland, ``xclip`` on
    X11, ``pngpaste`` on macOS -- and reads the first available one's output
    without a shell. ``total_timeout`` bounds the whole probe, every tool
    included; the default bounds each tool instead. No tool, or no image on
    the clipboard, is an ``AttachmentError``.
    """
    commands = (
        ("wl-paste", ("wl-paste", "--type", "image/png")),
        ("xclip", ("xclip", "-selection", "clipboard", "-t", "image/png", "-o")),
        ("pngpaste", ("pngpaste", "-")),
    )
    available = [(tool, command) for tool, command in commands if shutil.which(tool)]
    if not available:
        raise AttachmentError("no clipboard tool available (tried wl-paste, xclip, pngpaste)")
    budget = _CLIPBOARD_TIMEOUT if total_timeout is None else total_timeout
    deadline = time.monotonic() + budget
    for _, command in available:
        if deadline <= time.monotonic():
            break
        tool_deadline = (
            deadline if total_timeout is not None else time.monotonic() + _CLIPBOARD_TIMEOUT
        )
        data = _clipboard_bytes(command, tool_deadline)
        if not data:
            continue
        media_type = _sniff(data)
        if media_type is None:
            continue
        return _part(Path(f"clipboard.{_EXTENSIONS[media_type]}"), data, media_type)
    raise AttachmentError("no image on the clipboard")
