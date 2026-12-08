"""The contract's text helpers: clip budgets, digests, atomic writes."""

import hashlib
import stat
from pathlib import Path

import pytest
from coco.api.files import atomic_write, file_digest
from coco.api.text import clip, digest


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


def test_atomic_write_keeps_an_existing_files_mode(tmp_path: Path):
    """The rewritten file keeps the mode it already had."""
    target = tmp_path / "file.yaml"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o640)
    atomic_write(target, "new\n")
    assert stat.S_IMODE(target.stat().st_mode) == 0o640


def test_atomic_write_creates_a_private_file(tmp_path: Path):
    """A new file is 0600."""
    target = tmp_path / "file.yaml"
    atomic_write(target, "secret\n")
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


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
