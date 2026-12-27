"""Encoding safety and raw-byte digests for the built-in file tools.

The scenarios cover the wire format the tools promise: Latin-1 files keep
their byte values across edits and refuse characters they cannot carry, UTF-8
files keep the old digest and repeat-read behavior, a UTF-8 BOM is hidden from
the text and written back once, binary files are refused instead of being
replaced, and digests follow raw bytes rather than the decoded view.
"""

import errno
import hashlib
import os
import stat
from pathlib import Path

import pytest
from coco.tools import builtin
from coco.tools.textfile import (
    EOL_CRLF,
    EOL_LF,
    BinaryFileError,
    MixedLineEndingError,
    UndecodableError,
    UnencodableError,
    default_eol,
)

pytestmark = pytest.mark.anyio


def platform_newline() -> bytes:
    """The newline a new file or inserted line uses on this platform."""
    return b"\r\n" if default_eol() == EOL_CRLF else b"\n"


def raw_footer(raw: bytes, text: str) -> str:
    """The digest footer of ``text`` stored as ``raw`` bytes."""
    digest = hashlib.sha256(raw).hexdigest()[:16]
    return f"(sha256:{digest}, {len(text.splitlines())} lines, {len(raw)} bytes)"


def footer_digest(result: str) -> str:
    """The ``sha256:…`` value on a result's footer or repeat-read line."""
    for line in reversed(result.splitlines()):
        if "sha256:" in line:
            return line[line.index("sha256:") :].split(",", 1)[0]
    raise AssertionError(f"no digest in result: {result!r}")


async def test_latin1_read_displays_and_edit_preserves_the_high_byte(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = "caf\xe9\n".encode("latin-1")
    path = tmp_path / "latin.txt"
    path.write_bytes(source)

    out = await builtin.ReadFile().run({"path": "latin.txt"})
    assert out == f"café\n{raw_footer(source, 'café\n')}"
    assert "�" not in out

    edited = await builtin.EditFile().run(
        {"path": "latin.txt", "old_string": "caf", "new_string": "CAF"}
    )
    landed = "CAFé\n".encode("latin-1")
    assert path.read_bytes() == landed
    assert b"\xef\xbf\xbd" not in path.read_bytes()
    assert edited == (
        "edited latin.txt (1 -> 1 lines)\n"
        "--- a/latin.txt\n+++ b/latin.txt\n@@ -1 +1 @@\n-café\n+CAFé\n"
        f"{raw_footer(landed, 'CAFé\n')}"
    )


async def test_latin1_write_refuses_unrepresentable_text_and_keeps_the_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = "caf\xe9\n".encode("latin-1")
    path = tmp_path / "latin.txt"
    path.write_bytes(source)
    read = await builtin.ReadFile().run({"path": "latin.txt"})
    token = footer_digest(read)

    with pytest.raises(ValueError) as raised:
        await builtin.WriteFile().run(
            {"path": "latin.txt", "content": "price €\n", "expected_digest": token}
        )

    message = str(raised.value)
    assert "€" in message
    assert "Latin-1" in message
    assert "not representable" in message
    assert path.read_bytes() == source
    assert list(tmp_path.iterdir()) == [path], "no temp file outlives the refusal"

    overwritten = await builtin.WriteFile().run(
        {"path": "latin.txt", "content": "café\n", "expected_digest": token}
    )
    assert path.read_bytes() == "café\n".encode("latin-1")
    assert overwritten.endswith(raw_footer(b"caf\xe9\n", "café\n"))


async def test_utf8_edits_overwrites_and_repeat_reads_match_the_old_behavior(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "f.txt"
    path.write_text("alpha\nbeta\n", encoding="utf-8")
    tool = builtin.ReadFile()

    raw = b"alpha\nbeta\n"
    first = await tool.run({"path": "f.txt"})
    assert first == f"alpha\nbeta\n{raw_footer(raw, 'alpha\nbeta\n')}"
    digest = footer_digest(first)
    assert digest == "sha256:" + hashlib.sha256(raw).hexdigest()[:16]

    repeat = await tool.run({"path": "f.txt"})
    assert repeat.startswith(
        "(unchanged since your earlier read of f.txt: 2 lines, 11 bytes, sha256:"
    )
    assert digest in repeat
    assert "force=true" in repeat

    edited = await builtin.EditFile().run(
        {"path": "f.txt", "old_string": "beta", "new_string": "gamma"}
    )
    landed = b"alpha\ngamma\n"
    assert path.read_bytes() == landed
    assert edited.startswith("edited f.txt (1 -> 1 lines)\n")
    assert edited.endswith(raw_footer(landed, "alpha\ngamma\n"))

    with pytest.raises(ValueError, match="changed since your read"):
        await builtin.WriteFile().run(
            {"path": "f.txt", "content": "new\n", "expected_digest": digest}
        )
    assert path.read_bytes() == landed

    fresh = footer_digest(await tool.run({"path": "f.txt"}))
    out = await builtin.WriteFile().run(
        {"path": "f.txt", "content": "new\n", "expected_digest": fresh}
    )
    assert path.read_bytes() == b"new\n"
    assert out == (
        "overwrote f.txt (1 lines, 4 bytes)\n"
        "--- a/f.txt\n+++ b/f.txt\n@@ -1,2 +1 @@\n-alpha\n-gamma\n+new\n"
        f"{raw_footer(b'new\n', 'new\n')}"
    )


async def test_utf8_bom_is_hidden_written_once_and_counted_in_bytes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "bom.txt"
    bom = b"\xef\xbb\xbf"
    raw = bom + b"alpha\nbeta\n"
    path.write_bytes(raw)

    out = await builtin.ReadFile().run({"path": "bom.txt"})
    assert "﻿" not in out
    assert out == f"alpha\nbeta\n{raw_footer(raw, 'alpha\nbeta\n')}"
    assert "2 lines, 14 bytes" in out

    edited = await builtin.EditFile().run(
        {"path": "bom.txt", "old_string": "beta", "new_string": "gamma"}
    )
    landed = bom + b"alpha\ngamma\n"
    assert path.read_bytes() == landed
    assert path.read_bytes().count(bom) == 1
    assert edited.endswith(raw_footer(landed, "alpha\ngamma\n"))

    token = footer_digest(edited)
    await builtin.WriteFile().run(
        {"path": "bom.txt", "content": "new\n", "expected_digest": token}
    )
    assert path.read_bytes() == bom + b"new\n"


async def test_binary_with_nul_is_refused_by_read_and_edit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw = b"head\x00tail\n"
    path = tmp_path / "blob.bin"
    path.write_bytes(raw)

    with pytest.raises(ValueError, match="binary") as read_error:
        await builtin.ReadFile().run({"path": "blob.bin"})
    assert "�" not in str(read_error.value)

    with pytest.raises(ValueError, match="binary"):
        await builtin.EditFile().run(
            {"path": "blob.bin", "old_string": "head", "new_string": "HEAD"}
        )
    assert path.read_bytes() == raw

    token = "sha256:" + hashlib.sha256(raw).hexdigest()[:16]
    with pytest.raises(ValueError, match="binary"):
        await builtin.WriteFile().run(
            {"path": "blob.bin", "content": "text\n", "expected_digest": token}
        )
    assert path.read_bytes() == raw


async def test_repeat_read_and_digest_follow_raw_bytes_not_decoded_text(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "f.txt"
    path.write_bytes(b"alpha\n")
    tool = builtin.ReadFile()

    first = await tool.run({"path": "f.txt"})
    old_token = footer_digest(first)

    path.write_bytes(b"\xef\xbb\xbfalpha\n")
    second = await tool.run({"path": "f.txt"})
    assert "unchanged" not in second
    assert second == f"alpha\n{raw_footer(b'\xef\xbb\xbfalpha\n', 'alpha\n')}"

    with pytest.raises(ValueError, match="changed since your read"):
        await builtin.WriteFile().run(
            {"path": "f.txt", "content": "new\n", "expected_digest": old_token}
        )
    assert path.read_bytes() == b"\xef\xbb\xbfalpha\n"


async def test_a_failed_edit_leaves_bytes_and_directory_untouched(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = "caf\xe9\n".encode("latin-1")
    path = tmp_path / "latin.txt"
    path.write_bytes(source)

    with pytest.raises(ValueError, match="not representable"):
        await builtin.EditFile().run(
            {"path": "latin.txt", "old_string": "caf", "new_string": "café €"}
        )

    assert path.read_bytes() == source
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("replace_all", [False, True])
async def test_an_empty_old_string_is_refused_and_leaves_the_file(
    tmp_path, monkeypatch, replace_all
):
    monkeypatch.chdir(tmp_path)
    source = b"abc\n"
    path = tmp_path / "f.txt"
    path.write_bytes(source)

    with pytest.raises(ValueError, match="old_string must not be empty"):
        await builtin.EditFile().run(
            {
                "path": "f.txt",
                "old_string": "",
                "new_string": "X",
                "replace_all": replace_all,
            }
        )

    assert path.read_bytes() == source
    assert list(tmp_path.iterdir()) == [path]


async def test_an_empty_old_string_is_refused_on_an_empty_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "empty.txt"
    path.write_bytes(b"")

    with pytest.raises(ValueError, match="old_string must not be empty"):
        await builtin.EditFile().run(
            {"path": "empty.txt", "old_string": "", "new_string": "X"}
        )

    assert path.read_bytes() == b""
    assert list(tmp_path.iterdir()) == [path]


def test_edit_file_schema_requires_a_non_empty_old_string():
    schema = builtin.EditFile().parameters
    assert schema["properties"]["old_string"]["minLength"] == 1


async def test_grep_skips_binary_files_and_counts_them(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ok.txt").write_text("needle\n")
    (tmp_path / "blob.bin").write_bytes(b"needle\x00\n")

    out = await builtin.Grep().run({"pattern": "needle"})

    assert out == "ok.txt:1: needle\n(skipped 1 binary or undecodable file)"


async def test_crlf_file_reads_as_lf_and_edits_stay_crlf(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw = b"one\r\ntwo\r\nthree\r\n"
    path = tmp_path / "crlf.txt"
    path.write_bytes(raw)

    tool = builtin.ReadFile()
    out = await tool.run({"path": "crlf.txt"})
    assert "\r" not in out
    assert out == f"one\ntwo\nthree\n{raw_footer(raw, 'one\ntwo\nthree\n')}"

    repeat = await tool.run({"path": "crlf.txt"})
    assert repeat.startswith(
        f"(unchanged since your earlier read of crlf.txt: 3 lines, {len(raw)} bytes, sha256:"
    )

    edited = await builtin.EditFile().run(
        {"path": "crlf.txt", "old_string": "one\ntwo", "new_string": "ONE\nTWO"}
    )
    landed = b"ONE\r\nTWO\r\nthree\r\n"
    assert path.read_bytes() == landed
    assert edited.startswith("edited crlf.txt (2 -> 2 lines)\n")
    assert edited.endswith(raw_footer(landed, "ONE\nTWO\nthree\n"))

    token = footer_digest(edited)
    overwritten = await builtin.WriteFile().run(
        {"path": "crlf.txt", "content": "new\nlines\n", "expected_digest": token}
    )
    landed = b"new\r\nlines\r\n"
    assert path.read_bytes() == landed
    assert overwritten.startswith("overwrote crlf.txt (2 lines, 12 bytes)\n")
    assert overwritten.endswith(raw_footer(landed, "new\nlines\n"))


async def test_cr_only_and_no_eol_files_keep_their_shape(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cr_path = tmp_path / "cr.txt"
    cr_path.write_bytes(b"a\rb\r")
    out = await builtin.ReadFile().run({"path": "cr.txt"})
    assert out == f"a\nb\n{raw_footer(b'a\rb\r', 'a\nb\n')}"
    await builtin.EditFile().run(
        {"path": "cr.txt", "old_string": "b", "new_string": "B"}
    )
    assert cr_path.read_bytes() == b"a\rB\r"

    bare_path = tmp_path / "bare.txt"
    bare_path.write_bytes(b"abc")
    out = await builtin.ReadFile().run({"path": "bare.txt"})
    assert out == f"abc\n{raw_footer(b'abc', 'abc')}"
    await builtin.EditFile().run(
        {"path": "bare.txt", "old_string": "abc", "new_string": "a\nb"}
    )
    assert bare_path.read_bytes() == b"a" + platform_newline() + b"b"

    no_trailing = tmp_path / "nostrail.txt"
    no_trailing.write_bytes(b"a\r\nb")
    await builtin.EditFile().run(
        {"path": "nostrail.txt", "old_string": "a", "new_string": "A"}
    )
    assert no_trailing.read_bytes() == b"A\r\nb"

    created = tmp_path / "new.txt"
    await builtin.WriteFile().run({"path": "new.txt", "content": "a\r\nb\r\n"})
    assert created.read_bytes() == (
        b"a" + platform_newline() + b"b" + platform_newline()
    )


def test_default_eol_follows_the_platform_separator(monkeypatch):
    """The platform default is CRLF only for a CRLF separator, else LF."""
    monkeypatch.setattr(os, "linesep", "\r\n")
    assert default_eol() == EOL_CRLF
    monkeypatch.setattr(os, "linesep", "\n")
    assert default_eol() == EOL_LF


async def test_new_files_and_no_eol_insertions_use_the_platform_default_eol(
    tmp_path, monkeypatch
):
    """With a CRLF platform separator, a new file and the first newline
    inserted into an EOL_NONE file both land as CRLF."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(os, "linesep", "\r\n")

    created = tmp_path / "new.txt"
    await builtin.WriteFile().run(
        {"path": "new.txt", "content": "a\r\nb\n"}
    )
    assert created.read_bytes() == b"a\r\nb\r\n"

    bare = tmp_path / "bare.txt"
    bare.write_bytes(b"abc")
    await builtin.EditFile().run(
        {"path": "bare.txt", "old_string": "abc", "new_string": "a\nb"}
    )
    assert bare.read_bytes() == b"a\r\nb"


async def test_existing_single_eol_files_keep_their_endings_under_crlf_platform(
    tmp_path, monkeypatch
):
    """The platform default never rewrites an existing LF, CRLF or CR file."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(os, "linesep", "\r\n")

    lf = tmp_path / "lf.txt"
    lf.write_bytes(b"one\ntwo\n")
    await builtin.EditFile().run(
        {"path": "lf.txt", "old_string": "two", "new_string": "TWO\nTHREE"}
    )
    assert lf.read_bytes() == b"one\nTWO\nTHREE\n"

    crlf = tmp_path / "crlf.txt"
    crlf.write_bytes(b"one\r\ntwo\r\n")
    await builtin.EditFile().run(
        {"path": "crlf.txt", "old_string": "two", "new_string": "TWO\nTHREE"}
    )
    assert crlf.read_bytes() == b"one\r\nTWO\r\nTHREE\r\n"

    cr = tmp_path / "cr.txt"
    cr.write_bytes(b"one\rtwo\r")
    await builtin.EditFile().run(
        {"path": "cr.txt", "old_string": "two", "new_string": "TWO\nTHREE"}
    )
    assert cr.read_bytes() == b"one\rTWO\rTHREE\r"


async def test_posix_new_file_keeps_lf_even_for_crlf_input(tmp_path, monkeypatch):
    """With the POSIX separator, normalized CRLF input lands as LF."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(os, "linesep", "\n")
    created = tmp_path / "posix.txt"
    await builtin.WriteFile().run(
        {"path": "posix.txt", "content": "a\r\nb\r\n"}
    )
    assert created.read_bytes() == b"a\nb\n"


async def test_mixed_line_endings_read_and_search_but_refuse_writes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw = b"alpha\r\nbeta\ngamma\r"
    path = tmp_path / "mixed.txt"
    path.write_bytes(raw)

    out = await builtin.ReadFile().run({"path": "mixed.txt"})
    assert out == f"alpha\nbeta\ngamma\n{raw_footer(raw, 'alpha\nbeta\ngamma\n')}"
    assert await builtin.Grep().run({"pattern": "beta"}) == "mixed.txt:2: beta"

    with pytest.raises(MixedLineEndingError) as edited:
        await builtin.EditFile().run(
            {"path": "mixed.txt", "old_string": "beta", "new_string": "BETA"}
        )
    message = str(edited.value)
    assert "mixed.txt" in message
    assert "mixed line endings" in message
    assert "normalize" in message
    assert path.read_bytes() == raw

    token = footer_digest(out)
    with pytest.raises(MixedLineEndingError) as overwritten:
        await builtin.WriteFile().run(
            {"path": "mixed.txt", "content": "new\n", "expected_digest": token}
        )
    assert "mixed line endings" in str(overwritten.value)
    assert path.read_bytes() == raw


async def test_after_write_notes_keep_the_decode_error_type(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def notify(**facts: object) -> list[str | None]:
        return ["note: inspect the file"]

    binary = b"head\x00tail\n"
    blob = tmp_path / "blob.bin"
    blob.write_bytes(binary)
    with pytest.raises(BinaryFileError) as refused:
        await builtin.EditFile(notify=notify).run(
            {"path": "blob.bin", "old_string": "head", "new_string": "HEAD"}
        )
    assert "binary" in str(refused.value)
    assert str(refused.value).endswith("\nnote: inspect the file")
    assert isinstance(refused.value.__cause__, BinaryFileError)
    assert blob.read_bytes() == binary

    broken_bom = tmp_path / "bom.bin"
    broken_bom.write_bytes(b"\xef\xbb\xbf\xff")
    with pytest.raises(UndecodableError) as undecoded:
        await builtin.EditFile(notify=notify).run(
            {"path": "bom.bin", "old_string": "x", "new_string": "y"}
        )
    assert str(undecoded.value).endswith("\nnote: inspect the file")
    assert isinstance(undecoded.value.__cause__, UndecodableError)


async def test_after_write_notes_keep_the_unencodable_error_type(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = "caf\xe9\n".encode("latin-1")
    path = tmp_path / "latin.txt"
    path.write_bytes(source)
    token = footer_digest(await builtin.ReadFile().run({"path": "latin.txt"}))

    def notify(**facts: object) -> list[str | None]:
        return ["note: still latin-1"]

    with pytest.raises(UnencodableError) as refused:
        await builtin.WriteFile(notify=notify).run(
            {"path": "latin.txt", "content": "price €\n", "expected_digest": token}
        )
    message = str(refused.value)
    assert "€" in message
    assert message.endswith("\nnote: still latin-1")
    assert isinstance(refused.value.__cause__, UnencodableError)
    assert path.read_bytes() == source


async def test_an_unrebuildable_third_party_error_keeps_its_object(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    class ThirdPartyError(Exception):
        def __init__(self, detail: str, code: int) -> None:
            super().__init__(detail)
            self.code = code

    original = ThirdPartyError("disk full", 28)

    def fail(path: Path, data: bytes) -> None:
        raise original

    monkeypatch.setattr(builtin, "atomic_write_bytes", fail)

    def note(**facts: object) -> list[str | None]:
        return ["note: check disk"]

    with pytest.raises(ThirdPartyError) as raised:
        await builtin.WriteFile(notify=note).run(
            {"path": "f.txt", "content": "x\n"}
        )
    assert raised.value is original
    assert original.code == 28
    assert str(original).endswith("\nnote: check disk")
    assert "note: check disk" in getattr(original, "__notes__", [])


async def test_grep_skips_an_unreadable_file_and_keeps_searching(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.txt").write_text("needle\n")
    (tmp_path / "bad.txt").write_text("needle\n")
    (tmp_path / "c.txt").write_text("needle\n")

    original = Path.read_bytes

    def read(self: Path) -> bytes:
        if self.name == "bad.txt":
            raise PermissionError("denied")
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", read)
    out = await builtin.Grep().run({"pattern": "needle"})
    assert out == "a.txt:1: needle\nc.txt:1: needle\n(skipped 1 unreadable file)"
    assert await builtin.Grep().run({"pattern": "zebra"}) == (
        "(no matches)\n(skipped 1 unreadable file)"
    )


@pytest.mark.parametrize(
    ("codec", "bom", "name"),
    [
        ("utf-16-le", b"\xff\xfe", "le.txt"),
        ("utf-16-be", b"\xfe\xff", "be.txt"),
    ],
)
async def test_utf16_boms_round_trip_and_write_a_single_bom(
    tmp_path, monkeypatch, codec, bom, name
):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / name
    text = "alpha\nbeta\n"
    raw = bom + text.encode(codec)
    path.write_bytes(raw)

    out = await builtin.ReadFile().run({"path": name})
    assert "﻿" not in out
    assert out == f"alpha\nbeta\n{raw_footer(raw, text)}"

    edited = await builtin.EditFile().run(
        {"path": name, "old_string": "beta", "new_string": "gamma"}
    )
    landed = bom + "alpha\ngamma\n".encode(codec)
    assert path.read_bytes() == landed
    assert path.read_bytes().count(bom) == 1
    assert edited.endswith(raw_footer(landed, "alpha\ngamma\n"))

    token = footer_digest(edited)
    await builtin.WriteFile().run(
        {"path": name, "content": "new\n", "expected_digest": token}
    )
    assert path.read_bytes() == bom + "new\n".encode(codec)
    assert path.read_bytes().count(bom) == 1


@pytest.mark.parametrize(
    ("bom", "label"),
    [(b"\xff\xfe", "UTF-16 LE"), (b"\xfe\xff", "UTF-16 BE")],
)
async def test_invalid_utf16_payload_raises_undecodable(
    tmp_path, monkeypatch, bom, label
):
    monkeypatch.chdir(tmp_path)
    raw = bom + b"A\x00B"  # odd payload length for both codecs
    path = tmp_path / "broken.txt"
    path.write_bytes(raw)

    with pytest.raises(UndecodableError) as refused:
        await builtin.ReadFile().run({"path": "broken.txt"})
    message = str(refused.value)
    assert "broken.txt" in message
    assert label in message
    assert path.read_bytes() == raw


@pytest.mark.parametrize(
    ("codec", "bom", "name"),
    [
        ("utf-32-le", b"\xff\xfe\x00\x00", "le32.txt"),
        ("utf-32-be", b"\x00\x00\xfe\xff", "be32.txt"),
    ],
)
async def test_utf32_boms_are_detected_before_utf16_and_round_trip(
    tmp_path, monkeypatch, codec, bom, name
):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / name
    text = "alpha\nbeta\n"
    raw = bom + text.encode(codec)
    path.write_bytes(raw)

    out = await builtin.ReadFile().run({"path": name})
    assert "﻿" not in out
    assert out == f"alpha\nbeta\n{raw_footer(raw, text)}"

    edited = await builtin.EditFile().run(
        {"path": name, "old_string": "beta", "new_string": "gamma"}
    )
    landed = bom + "alpha\ngamma\n".encode(codec)
    assert path.read_bytes() == landed
    assert path.read_bytes().count(bom) == 1
    assert edited.endswith(raw_footer(landed, "alpha\ngamma\n"))

    token = footer_digest(edited)
    await builtin.WriteFile().run(
        {"path": name, "content": "new\n", "expected_digest": token}
    )
    assert path.read_bytes() == bom + "new\n".encode(codec)
    assert path.read_bytes().count(bom) == 1


@pytest.mark.parametrize(
    ("bom", "label"),
    [(b"\xff\xfe\x00\x00", "UTF-32 LE"), (b"\x00\x00\xfe\xff", "UTF-32 BE")],
)
async def test_invalid_utf32_payload_raises_undecodable(
    tmp_path, monkeypatch, bom, label
):
    monkeypatch.chdir(tmp_path)
    raw = bom + b"A\x00B"  # payload length not a multiple of four
    path = tmp_path / "broken.txt"
    path.write_bytes(raw)

    with pytest.raises(UndecodableError) as refused:
        await builtin.ReadFile().run({"path": "broken.txt"})
    message = str(refused.value)
    assert "broken.txt" in message
    assert label in message
    assert path.read_bytes() == raw


async def test_bomless_utf32_stays_binary_and_is_never_sniffed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw = "alpha\n".encode("utf-32-le")  # UTF-8 fails; the NULs read as binary
    path = tmp_path / "nosniff.txt"
    path.write_bytes(raw)

    with pytest.raises(BinaryFileError, match="NUL"):
        await builtin.ReadFile().run({"path": "nosniff.txt"})
    assert path.read_bytes() == raw


async def test_control_byte_share_decides_binary_versus_text(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    at_threshold = b"abc\xff\x01defgh"  # 1 control in 10 bytes: allowed
    text_path = tmp_path / "text.bin"
    text_path.write_bytes(at_threshold)
    out = await builtin.ReadFile().run({"path": "text.bin"})
    assert out.startswith("abcÿ\x01defgh\n")

    over_threshold = b"abc\xff\x01\x02defg"  # 2 controls in 10 bytes: binary
    binary_path = tmp_path / "binary.bin"
    binary_path.write_bytes(over_threshold)
    with pytest.raises(BinaryFileError, match="control bytes"):
        await builtin.ReadFile().run({"path": "binary.bin"})
    assert binary_path.read_bytes() == over_threshold


async def test_after_write_notes_keep_oserror_type_errno_and_message(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    directory = tmp_path / "adir"
    directory.mkdir()

    def notify(**facts: object) -> list[str | None]:
        return ["note: inspect the directory"]

    with pytest.raises(OSError) as refused:
        await builtin.WriteFile(notify=notify).run(
            {"path": "adir", "content": "x\n"}
        )
    error = refused.value
    if os.name == "nt":
        assert isinstance(error, PermissionError)
        assert error.errno == errno.EACCES
    else:
        assert isinstance(error, IsADirectoryError)
        assert error.errno == errno.EISDIR
    assert "note: inspect the directory" in str(error)
    assert type(error.__cause__) is type(error)
    assert directory.is_dir()


async def test_writes_keep_symlink_target_mode_and_create_new_files_0600(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "real.txt"
    target.write_text("alpha\n")
    if os.name != "nt":
        target.chmod(0o640)
    link = tmp_path / "link.txt"
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks are unusable here: {exc}")

    await builtin.EditFile().run(
        {"path": "link.txt", "old_string": "alpha", "new_string": "beta"}
    )

    assert link.is_symlink()
    assert link.samefile(target)
    assert target.read_text() == "beta\n"
    if os.name != "nt":
        assert stat.S_IMODE(target.stat().st_mode) == 0o640

    created = tmp_path / "new.txt"
    await builtin.WriteFile().run({"path": "new.txt", "content": "x\n"})
    if os.name != "nt":
        assert stat.S_IMODE(created.stat().st_mode) == 0o600
