"""The local secret encryption: roundtrip, tamper detection, keyfile rules.

Boundary reminder for every test here: the scheme is at-rest obfuscation with
a machine-local key, not protection against an attacker who controls the
account. What the tests pin is that values do not sit on disk in plaintext
and that any tampering is detected.
"""

import os
import stat
import threading
from pathlib import Path

import pytest
from coco.api.errors import ConfigError
from coco.core import crypto
from coco.core.crypto import decrypt, encrypt, load_or_create_keyfile


def test_roundtrip_preserves_unicode_and_spaces(tmp_path):
    key = load_or_create_keyfile(tmp_path / ".keyfile")
    value = "sk-测试-🔑 with spaces"

    assert decrypt(encrypt(value, key), key) == value


def test_the_keyfile_is_created_once_with_owner_only_permissions(tmp_path):
    path = tmp_path / ".keyfile"
    key = load_or_create_keyfile(path)

    assert len(key) == 32
    if os.name != "nt":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    again = load_or_create_keyfile(path)
    assert again == key, "an existing keyfile is kept, not regenerated"


def test_a_corrupt_keyfile_is_an_error(tmp_path):
    path = tmp_path / ".keyfile"
    path.write_bytes(b"short")

    with pytest.raises(ConfigError):
        load_or_create_keyfile(path)


def test_concurrent_first_use_returns_one_shared_key(tmp_path):
    path = tmp_path / ".keyfile"
    workers = 8
    barrier = threading.Barrier(workers)
    results: list[bytes] = []
    lock = threading.Lock()

    def call() -> None:
        barrier.wait()
        key = load_or_create_keyfile(path)
        with lock:
            results.append(key)

    threads = [threading.Thread(target=call) for _ in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(results) == workers
    assert set(results) == {path.read_bytes()}


@pytest.mark.posix_only
def test_the_keyfile_is_never_observable_with_group_or_world_bits(tmp_path, monkeypatch):
    path = tmp_path / ".keyfile"
    previous_umask = os.umask(0)
    seen_modes: list[int] = []
    real_write = os.write
    real_link = os.link

    def checked_write(fd: int, data: bytes) -> int:
        seen_modes.append(stat.S_IMODE(os.fstat(fd).st_mode))
        return real_write(fd, data)

    def checked_link(src: str, dst: str) -> None:
        real_link(src, dst)
        seen_modes.append(stat.S_IMODE(Path(dst).stat().st_mode))

    monkeypatch.setattr(crypto.os, "write", checked_write)
    monkeypatch.setattr(crypto.os, "link", checked_link)
    try:
        load_or_create_keyfile(path)
    finally:
        os.umask(previous_umask)

    assert seen_modes
    assert all(mode & 0o077 == 0 for mode in seen_modes)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_a_failed_write_leaves_no_partial_keyfile(tmp_path, monkeypatch):
    path = tmp_path / ".keyfile"
    real_write = os.write
    calls = 0

    def failing_write(fd: int, data: bytes) -> int:
        nonlocal calls
        calls += 1
        if calls == 1:
            return real_write(fd, bytes(data[:4]))
        raise OSError("disk full")

    monkeypatch.setattr(crypto.os, "write", failing_write)

    with pytest.raises(OSError):
        load_or_create_keyfile(path)

    assert not path.exists()
    assert list(tmp_path.iterdir()) == []


def test_tampering_is_detected(tmp_path):
    key = load_or_create_keyfile(tmp_path / ".keyfile")
    value = encrypt("sk-test", key)
    tampered = value[:-2] + ("AA" if not value.endswith("AA") else "BB")

    with pytest.raises(ConfigError):
        decrypt(tampered, key)


def test_the_wrong_key_cannot_decrypt(tmp_path):
    key = load_or_create_keyfile(tmp_path / "a")
    other = load_or_create_keyfile(tmp_path / "b")

    with pytest.raises(ConfigError):
        decrypt(encrypt("sk-test", key), other)


def test_a_non_encrypted_value_is_rejected(tmp_path):
    key = load_or_create_keyfile(tmp_path / ".keyfile")

    with pytest.raises(ConfigError):
        decrypt("sk-plain", key)
