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
import hashlib
import hmac
import secrets
from pathlib import Path

from coco.api.errors import ConfigError

PREFIX = "enc:v1:"
NONCE_BYTES = 16
TAG_BYTES = 32
KEY_BYTES = 32


def is_encrypted(value: str) -> bool:
    """Whether a credentials value is an ``enc:`` ciphertext."""
    return value.startswith(PREFIX)


def load_or_create_keyfile(path: Path) -> bytes:
    """The machine-local key, generated on first use with 0600 permissions."""
    if path.exists():
        key = path.read_bytes()
        if len(key) != KEY_BYTES:
            raise ConfigError(
                f"{path}: the keyfile is corrupt (expected {KEY_BYTES} bytes); "
                f"delete it and re-enter your secrets"
            )
        return key
    key = secrets.token_bytes(KEY_BYTES)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(key)
    path.chmod(0o600)
    return key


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
