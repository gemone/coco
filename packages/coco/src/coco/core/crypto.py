"""Local secret encryption for credentials values.

A machine-local keyfile (created on first use, 0600) holds 32 random bytes;
values are stored as ``enc:v1:<base64(nonce ‖ ciphertext ‖ tag)>`` where the
keystream is HMAC-SHA256(key, nonce ‖ counter) and the tag is
HMAC-SHA256(key, nonce ‖ ciphertext).

Boundary, stated plainly: this is at-rest obfuscation against casual reads of
the file. The key lives on the same machine, so it is not protection against
an attacker who controls the account.
"""

import base64
import contextlib
import hashlib
import hmac
import os
import secrets
import tempfile
from pathlib import Path

from coco.api.errors import ConfigError

PREFIX = "enc:v1:"
NONCE_BYTES = 16
TAG_BYTES = 32
KEY_BYTES = 32


def is_encrypted(value: str) -> bool:
    """Whether a credentials value is an ``enc:`` ciphertext."""
    return value.startswith(PREFIX)


def _read_keyfile(path: Path) -> bytes:
    key = path.read_bytes()
    if len(key) != KEY_BYTES:
        raise ConfigError(
            f"{path}: the keyfile is corrupt (expected {KEY_BYTES} bytes); "
            f"delete it and re-enter your secrets"
        )
    return key


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]


def load_or_create_keyfile(path: Path) -> bytes:
    """The machine-local key, created exclusively on first use.

    The key is staged in a sibling temp file that is 0600 from creation, then
    fsynced and landed without replacing an existing file: ``os.link`` keeps
    the link exclusive on POSIX, and ``O_CREAT | O_EXCL`` does the same on
    Windows where hard links may be unavailable. A caller that loses the race
    reads the winner's key, so concurrent first use shares one key. On any
    failure the partial temp file is removed and the error propagates.
    """
    try:
        return _read_keyfile(path)
    except FileNotFoundError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    key = secrets.token_bytes(KEY_BYTES)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp)
    try:
        if hasattr(os, "fchmod"):
            with contextlib.suppress(OSError):
                os.fchmod(fd, 0o600)
        try:
            _write_all(fd, key)
            os.fsync(fd)
        finally:
            os.close(fd)
        _land_keyfile(tmp_path, path)
    except FileExistsError:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        return _read_keyfile(path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise
    return key


def _land_keyfile(tmp_path: Path, path: Path) -> None:
    """Publish the staged keyfile at ``path`` without overwriting it."""
    try:
        if os.name == "posix":
            os.link(tmp_path, path)
        else:
            _land_exclusively(tmp_path, path)
    finally:
        with contextlib.suppress(OSError):
            tmp_path.unlink()


def _land_exclusively(tmp_path: Path, path: Path) -> None:
    """Fallback landing that creates ``path`` with ``O_CREAT | O_EXCL`` at 0600."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags, 0o600)
    try:
        _write_all(fd, tmp_path.read_bytes())
        os.fsync(fd)
    except BaseException:
        os.close(fd)
        with contextlib.suppress(OSError):
            path.unlink()
        raise
    os.close(fd)


def encrypt(secret: str, key: bytes) -> str:
    """Encrypt to an ``enc:v1:`` value. Each call uses a fresh nonce."""
    nonce = secrets.token_bytes(NONCE_BYTES)
    ciphertext = _keystream_xor(secret.encode(), key, nonce)
    tag = hmac.new(key, nonce + ciphertext, hashlib.sha256).digest()
    return PREFIX + base64.b64encode(nonce + ciphertext + tag).decode()


def decrypt(value: str, key: bytes) -> str:
    """Decrypt an ``enc:v1:`` value. A tampered value raises ConfigError."""
    if not value.startswith(PREFIX):
        raise ConfigError("the value is not an encrypted secret (missing enc:v1: prefix)")
    try:
        raw = base64.b64decode(value.removeprefix(PREFIX), validate=True)
    except Exception as exc:
        raise ConfigError(f"the encrypted value is not valid base64: {exc!r}") from exc
    if len(raw) < NONCE_BYTES + TAG_BYTES:
        raise ConfigError("the encrypted value is truncated")
    nonce, body = raw[:NONCE_BYTES], raw[NONCE_BYTES:]
    ciphertext, tag = body[:-TAG_BYTES], body[-TAG_BYTES:]
    expected = hmac.new(key, nonce + ciphertext, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected):
        raise ConfigError("the encrypted value failed its integrity check (wrong key or tampered)")
    return _keystream_xor(ciphertext, key, nonce).decode()


def _keystream_xor(data: bytes, key: bytes, nonce: bytes) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < len(data):
        block = hmac.new(key, nonce + counter.to_bytes(8, "big"), hashlib.sha256).digest()
        out.extend(block)
        counter += 1
    return bytes(a ^ b for a, b in zip(data, out, strict=False))
