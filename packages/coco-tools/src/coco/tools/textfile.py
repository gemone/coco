"""Decoding and encoding for the built-in file tools: one text file's bytes.

A file is decoded once into a :class:`TextFile` -- the raw bytes, the decoded
text in its LF view, the codec, the BOM, a display name and the line-ending
style. Detection is ordered and strict: a UTF-8, UTF-32 LE or UTF-32 BE, or
UTF-16 LE or UTF-16 BE BOM selects that codec and the BOM stays out of the
text; the UTF-32 BOMs are tested before the UTF-16 ones because a UTF-32 LE
BOM begins with the UTF-16 LE BOM. Otherwise strict UTF-8
is tried; a text that fails UTF-8 is judged binary when it carries NUL bytes
or a high share of non-text control bytes, and otherwise falls back to
Latin-1 only when re-encoding reproduces the original bytes exactly (and the
decoded text is free of binary markers).

The line-end model: a file whose line endings are all CRLF, LF or CR (or that
has none) records that style; a file mixing styles is marked mixed. The text
is always exposed as an LF view (no ``\\r`` from line endings), so reads,
diffs, line scanning and ``edit_file`` matching see one shape whatever the
wire format. ``new_string`` and ``write_file`` content are normalized to LF
first and converted to the recorded style before encoding; a file with no
line endings keeps them until inserted text carries a newline, which lands as
the platform default (:func:`default_eol`: CRLF on Windows, LF elsewhere).
Mixed line endings can be read and searched but are refused before any write.

A file keeps its wire format across writes: :meth:`TextFile.encode` returns
the original BOM followed by the text in the original codec, and refuses
characters that codec cannot represent instead of converting or replacing
them. New files are UTF-8 without a BOM and use the platform default line
endings (:func:`default_eol`: CRLF on Windows, LF elsewhere).
"""

import os
from dataclasses import dataclass
from typing import Literal

#: BOM bytes, codec and display name, in detection order.
_BOMS: tuple[tuple[bytes, str, str], ...] = (
    (b"\xef\xbb\xbf", "utf-8", "UTF-8"),
    # A UTF-32 LE BOM starts with the UTF-16 LE BOM, so these come first.
    (b"\xff\xfe\x00\x00", "utf-32-le", "UTF-32 LE"),
    (b"\x00\x00\xfe\xff", "utf-32-be", "UTF-32 BE"),
    (b"\xff\xfe", "utf-16-le", "UTF-16 LE"),
    (b"\xfe\xff", "utf-16-be", "UTF-16 BE"),
)

#: The line-ending styles a :class:`TextFile` records.
Eol = Literal["crlf", "lf", "cr", "none", "mixed"]
EOL_CRLF: Eol = "crlf"
EOL_LF: Eol = "lf"
EOL_CR: Eol = "cr"
EOL_NONE: Eol = "none"
EOL_MIXED: Eol = "mixed"


def default_eol() -> Eol:
    """The platform's default line-ending style: CRLF on Windows, LF elsewhere."""
    return EOL_CRLF if os.linesep == "\r\n" else EOL_LF


#: The newline sequence each single style writes.
_EOL_SEQUENCES: dict[str, str] = {
    EOL_CRLF: "\r\n",
    EOL_LF: "\n",
    EOL_CR: "\r",
}

#: A text-like fallback is refused as binary past this share of controls.
_CONTROL_RESERVE = 0.10


class TextFileError(ValueError):
    """A file that cannot be handled as text without losing or guessing bytes."""


class DecodeError(TextFileError):
    """The bytes could not be safely decoded as text."""


class BinaryFileError(DecodeError):
    """The bytes look binary, not text."""


class UndecodableError(DecodeError):
    """The bytes are text-like but no supported codec reproduces them."""


class UnencodableError(TextFileError):
    """The new text cannot be written in the file's own encoding."""


class MixedLineEndingError(TextFileError):
    """The file mixes line-ending styles, so editing it would conflate them."""


def _is_control(code: int) -> bool:
    """Whether a code point is a non-text control (NUL excepted, named first)."""
    if code in (0x09, 0x0A, 0x0B, 0x0C, 0x0D):
        return False
    return code < 0x20 or 0x7F <= code <= 0x9F


def _raw_binary_reason(data: bytes) -> str | None:
    """Why ``data`` looks binary, or ``None`` when it could be single-byte text."""
    if b"\x00" in data:
        return "contains NUL bytes"
    controls = sum(1 for byte in data if _is_control(byte))
    if controls and controls / len(data) > _CONTROL_RESERVE:
        return "contains a high share of non-text control bytes"
    return None


def _text_binary_reason(text: str) -> str | None:
    """Why decoded ``text`` looks binary, or ``None`` when it reads as text."""
    if "\x00" in text:
        return "contains NUL characters"
    controls = sum(1 for char in text if _is_control(ord(char)))
    if controls and controls / len(text) > _CONTROL_RESERVE:
        return "contains a high share of non-text control characters"
    return None


def _binary(where: str, reason: str) -> BinaryFileError:
    return BinaryFileError(
        f"{where} is a binary file ({reason}); it cannot be read or edited as text"
    )


def classify_eol(text: str) -> Eol:
    """The line-ending style ``text`` uses: one of CRLF, LF, CR, none or mixed."""
    kinds: set[Eol] = set()
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char == "\r":
            if index + 1 < length and text[index + 1] == "\n":
                kinds.add(EOL_CRLF)
                index += 2
            else:
                kinds.add(EOL_CR)
                index += 1
        elif char == "\n":
            kinds.add(EOL_LF)
            index += 1
        else:
            index += 1
    if not kinds:
        return EOL_NONE
    if len(kinds) > 1:
        return EOL_MIXED
    return next(iter(kinds))


def normalize_lf(text: str) -> str:
    """``text`` with every CRLF or lone CR line ending converted to LF."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _lf_view(text: str) -> str:
    """The LF view of a file's decoded text: no ``\\r`` from line endings."""
    return normalize_lf(text) if "\r" in text else text


def _apply_eol(text: str, eol: str) -> str:
    """LF ``text`` rewritten in the file's line-ending style."""
    sequence = _EOL_SEQUENCES.get(eol)
    if sequence is None or sequence == "\n":
        return text
    return text.replace("\n", sequence)


@dataclass(frozen=True)
class TextFile:
    """One text file decoded without byte loss."""

    raw: bytes
    text: str
    codec: str
    bom: bytes
    encoding: str
    eol: Eol = EOL_LF

    def check_writable(self, *, shown: str = "") -> None:
        """Refuse a file whose line endings mixed: writing would have to pick
        one style and silently rewrite the others."""
        if self.eol == EOL_MIXED:
            where = shown or "the file"
            raise MixedLineEndingError(
                f"{where} has mixed line endings; normalize its line endings to "
                "one style (LF or CRLF) before editing or overwriting it -- the "
                "file's bytes are unchanged"
            )

    def encode(self, text: str, *, shown: str = "") -> bytes:
        """``text`` in the file's own codec and line-ending style, the original
        BOM added back once. A file with no recorded line ending uses the
        platform default (:func:`default_eol`) for inserted newlines."""
        self.check_writable(shown=shown)
        eol = default_eol() if self.eol == EOL_NONE else self.eol
        converted = _apply_eol(normalize_lf(text), eol)
        try:
            payload = converted.encode(self.codec, errors="strict")
        except UnicodeEncodeError as exc:
            bad = converted[exc.start]
            where = shown or "the text"
            raise UnencodableError(
                f"cannot encode {where} as {self.encoding}: character {bad!r} "
                f"(U+{ord(bad):04X}) is not representable in {self.encoding}; "
                "remove or replace that character -- the file's encoding is kept"
            ) from exc
        return self.bom + payload


def _verified(
    data: bytes,
    text: str,
    codec: str,
    bom: bytes,
    label: str,
    where: str,
) -> TextFile:
    """``TextFile`` only when the decoded text reads as text and re-encodes to
    exactly ``data`` -- otherwise the decode is refused."""
    if (reason := _text_binary_reason(text)) is not None:
        raise _binary(where, reason)
    try:
        reencoded = text.encode(codec, errors="strict")
    except UnicodeEncodeError as exc:
        raise UndecodableError(
            f"{where} cannot be decoded as {label} without byte loss"
        ) from exc
    if bom + reencoded != data:
        raise UndecodableError(
            f"{where} cannot be decoded as {label} without changing its bytes"
        )
    eol = classify_eol(text)
    return TextFile(data, _lf_view(text), codec, bom, label, eol)


def decode(data: bytes, *, shown: str = "") -> TextFile:
    """Decode one file's bytes strictly, or raise :class:`DecodeError`.

    The detection order is fixed: a recognised BOM selects its codec and is
    remembered; otherwise strict UTF-8; then a binary check; then a Latin-1
    fallback whose round trip must reproduce ``data`` exactly.
    """
    where = shown or "file"
    for bom, codec, label in _BOMS:
        if data.startswith(bom):
            payload = data[len(bom) :]
            try:
                text = payload.decode(codec, errors="strict")
            except UnicodeDecodeError as exc:
                raise UndecodableError(
                    f"{where} has a {label} BOM but the bytes are not valid "
                    f"{label}: {exc.reason} at byte {len(bom) + exc.start}"
                ) from exc
            return _verified(data, text, codec, bom, label, where)
    try:
        text = data.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        if (reason := _raw_binary_reason(data)) is not None:
            raise _binary(where, reason) from exc
        latin = data.decode("latin-1")
        return _verified(data, latin, "latin-1", b"", "Latin-1", where)
    return _verified(data, text, "utf-8", b"", "UTF-8", where)


def encode_new(text: str, *, shown: str = "") -> bytes:
    """Encode a new file's text as UTF-8, no BOM, in the platform default line
    endings (:func:`default_eol`: CRLF on Windows, LF elsewhere)."""
    new_file = TextFile(
        raw=b"", text="", codec="utf-8", bom=b"", encoding="UTF-8", eol=default_eol()
    )
    return new_file.encode(text, shown=shown)
