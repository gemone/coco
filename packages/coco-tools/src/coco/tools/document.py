"""``read_document``: the text layer of a binary document, PDF first.

``read_file`` refuses a binary file, and a PDF is one: its text lives in
compressed object streams inside a binary container, so the bytes never
decode as text. This tool extracts the text layer with ``pypdf``, head-clipped
at the module's output cap, and closes the result with a
``(N pages, M chars extracted)`` note. Only the text layer is read: a PDF
without one -- a scanned or image-only document -- is a clear error naming
the file, not an empty success, and a non-PDF file is refused naming the
supported formats (PDF only in this first cut).

Extraction needs the optional ``doc`` extra (``pypdf``); without it the error
names the extra and how to enable it. Every extraction failure becomes a tool
error naming the file, never an exception that aborts the turn.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import anyio

#: The document formats this tool reads, by lowercase extension: the format
#: name the refusal text lists. PDF only in this first cut.
_FORMATS: Mapping[str, str] = {".pdf": "PDF"}


def _extract(path: Path, shown: str) -> tuple[str, int]:
    """The document's text and page count, or a tool error naming the file.

    ``pypdf`` is imported here so plugin discovery does not pay its import
    cost; a missing package is an error naming the ``doc`` extra, mirroring
    ``web_fetch``'s render-extra error.
    """
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ValueError(
            "read_document needs the doc extra: sync with 'coco-tools[doc]' "
            "(uv sync --all-packages --extra doc)"
        ) from exc
    try:
        reader = PdfReader(path)
        pages = [page.extract_text() or "" for page in reader.pages]
    except Exception as exc:
        raise ValueError(
            f"read_document: cannot extract text from {shown}: {exc}"
        ) from exc
    text = "\n".join(pages)
    if not text.strip():
        raise ValueError(
            f"read_document: no extractable text found in {shown} -- the PDF "
            "carries no text layer (a scanned or image-only document)"
        )
    return text, len(reader.pages)


def _render(path: Path, shown: str) -> str:
    """The tool result: the extracted text head-clipped at the module's
    output cap, then the trailing ``(N pages, M chars extracted)`` note."""
    from coco.tools.builtin import _head

    text, pages = _extract(path, shown)
    return f"{_head(text)}\n({pages} pages, {len(text)} chars extracted)"


class ReadDocument:
    """``read_document``: one binary document's text layer, head-clipped.

    The path resolves against the working tree like ``read_file``; a path
    that resolves outside the tree is refused. PDF is the supported format
    in this first cut.
    """

    def __init__(self, root: Path | None = None) -> None:
        self.name = "read_document"
        self._root = root
        self.description = (
            "Read a binary document under the working tree -- PDF only in this "
            "first cut -- and return its extracted text layer, head-clipped at "
            "30000 characters, ending with a (N pages, M chars extracted) "
            "note. read_file refuses these bytes. A PDF with no text layer (a "
            "scanned or image-only document) is an error stating no "
            "extractable text was found. Extraction needs the doc extra; "
            "without it the error names how to enable it. A non-PDF file is "
            "refused naming the supported formats (PDF)."
        )
        self.parameters: Mapping[str, Any] = {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "document path relative to the working tree; must "
                        "resolve inside the working tree"
                    ),
                }
            },
            "required": ["path"],
        }
        self.read_only = True

    async def run(self, arguments: Mapping[str, Any]) -> str:
        from coco.tools.builtin import _input_path

        root = (self._root if self._root is not None else Path.cwd()).resolve()
        shown = _input_path(str(arguments["path"]))
        path = (root / shown).resolve()
        if not path.is_relative_to(root):
            raise ValueError(
                f"read_document: {shown} is outside the working tree "
                f"{root.as_posix()}"
            )
        if path.is_dir():
            raise ValueError(
                f"{shown} is a directory — read_document reads files; glob lists directories"
            )
        suffix = path.suffix.lower()
        if suffix not in _FORMATS:
            supported = ", ".join(_FORMATS.values())
            raise ValueError(
                f"read_document: {shown} is not a supported document; "
                f"supported formats: {supported}"
            )
        return await anyio.to_thread.run_sync(_render, path, shown)
