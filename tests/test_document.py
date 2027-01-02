"""``read_document``: the text layer of a PDF, capped and noted.

The PDFs are built as raw bytes here, so the extraction path runs against
real files with no fixture binaries checked in; ``pypdf`` reads them.
"""

import sys

import pytest
from coco.tools.document import ReadDocument

pytestmark = pytest.mark.anyio


def minimal_pdf(text: str | None = "Hello from the document.") -> bytes:
    """A one-page PDF whose page draws ``text`` with the built-in Helvetica
    font; ``None`` builds the same page with no content stream -- a blank
    page with no text layer."""
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    if text is None:
        objects[2] = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] >>"
    else:
        content = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode("latin-1")
        objects.append(
            b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream"
        )
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n"
    ).encode()
    return bytes(out)


async def test_a_text_pdf_returns_its_text_with_the_page_note(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    text = "Hello from the document."
    (tmp_path / "doc.pdf").write_bytes(minimal_pdf(text))

    out = await ReadDocument().run({"path": "doc.pdf"})

    assert out == f"{text}\n(1 pages, {len(text)} chars extracted)"


def two_page_pdf(first: str, second: str) -> bytes:
    """A two-page PDF built like ``minimal_pdf`` but with two content
    streams: object 5 draws ``first`` on page 1, object 7 draws ``second``
    on page 2."""
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 6 0 R] /Count 2 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d >>\nstream\n" % len(first.encode("latin-1"))
        + f"BT /F1 12 Tf 20 100 Td ({first}) Tj ET".encode("latin-1")
        + b"\nendstream",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 7 0 R >>"
        ),
        b"<< /Length %d >>\nstream\n" % len(second.encode("latin-1"))
        + f"BT /F1 12 Tf 20 100 Td ({second}) Tj ET".encode("latin-1")
        + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n"
    ).encode()
    return bytes(out)


async def test_a_pdf_without_a_text_layer_is_an_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "scan.pdf").write_bytes(minimal_pdf(None))

    with pytest.raises(ValueError, match=r"no extractable text.*scan\.pdf"):
        await ReadDocument().run({"path": "scan.pdf"})


async def test_a_non_pdf_file_names_the_supported_formats(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("plain text")

    with pytest.raises(ValueError, match=r"notes\.txt.*supported formats: PDF"):
        await ReadDocument().run({"path": "notes.txt"})


async def test_a_path_outside_the_working_tree_is_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    outside = tmp_path.parent / "outside.pdf"
    outside.write_bytes(minimal_pdf())

    with pytest.raises(ValueError, match="outside the working tree"):
        await ReadDocument().run({"path": "../outside.pdf"})


async def test_missing_pypdf_names_the_doc_extra(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "doc.pdf").write_bytes(minimal_pdf())
    monkeypatch.setitem(sys.modules, "pypdf", None)

    with pytest.raises(ValueError, match=r"coco-tools\[doc\]"):
        await ReadDocument().run({"path": "doc.pdf"})


async def test_extraction_stops_once_the_text_passes_the_output_cap(
    tmp_path, monkeypatch
):
    """A page 1 that alone exceeds the cap stops extraction: page 2's text is
    never materialized, and the note reports the pages seen so far."""
    monkeypatch.chdir(tmp_path)
    first = "A" * 30_001  # one character past the 30000 output cap
    (tmp_path / "big.pdf").write_bytes(
        two_page_pdf(first, "SECOND-PAGE-MARKER")
    )

    out = await ReadDocument().run({"path": "big.pdf"})

    assert "SECOND-PAGE-MARKER" not in out
    assert out.startswith("A" * 30_000)
    assert f"(1 pages, {len(first)} chars extracted)" in out
