"""The local secret encryption: roundtrip, tamper detection, keyfile rules.

Boundary reminder for every test here: the scheme is at-rest obfuscation with
a machine-local key, not protection against an attacker who controls the
account. What the tests pin is that values do not sit on disk in plaintext
and that any tampering is detected.
"""

import os
import stat

import pytest
from coco.api.errors import ConfigError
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
