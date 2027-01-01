"""The notebook plugin: structured cell-level access to Jupyter notebooks.

A notebook is a JSON document whose cell sources are arrays of escaped strings
interleaved with outputs, execution counts, ids and metadata; the generic file
tools see only that JSON, so editing one cell means hand-editing escaped strings
where a single mistake corrupts the document. This plugin contributes two tools
over the parsed notebook -- ``notebook_read`` to render cell sources and
``notebook_edit`` to replace, insert or delete a cell -- and re-serializes every
other field untouched. Paths resolve against the session's working root like
the other file tools; a path outside the tree is refused.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path
from typing import Any

import anyio

from coco.api.context import Context
from coco.api.files import atomic_write_bytes
from coco.api.hooks import hookimpl
from coco.api.models import Session
from coco.api.shells import working_root
from coco.api.tools import Tool, ToolPlugin

#: The edit actions the tool accepts, in the order the error names them.
_ACTIONS = ("replace_source", "insert", "delete")

#: Both notebook tools refuse files over this many bytes before reading them
#: (the same limit ``read_file`` applies); a notebook with saved outputs can
#: run to hundreds of megabytes, and materializing one would stall the turn.
_NOTEBOOK_BYTES = 1024 * 1024

#: ``notebook_read`` without ``cell`` head-clips the rendered notebook at this
#: many characters, so a source-heavy notebook cannot flood the context.
_RENDER_LIMIT = 256 * 1024

#: The guidance lines the plugin adds while the notebook tools are present.
_GUIDANCE = (
    "For .ipynb files use notebook_read and notebook_edit instead of "
    "read_file and edit_file: they read and change cells through the parsed "
    "notebook and preserve outputs, execution counts and metadata.",
)

#: One lock per resolved notebook path: concurrent edits to one notebook
#: serialize their read-modify-write rather than losing each other's change.
_PATH_LOCKS: dict[str, threading.Lock] = {}
_PATH_LOCKS_GUARD = threading.Lock()


def _path_lock(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _PATH_LOCKS_GUARD:
        return _PATH_LOCKS.setdefault(key, threading.Lock())


def _input_path(value: str) -> str:
    """A caller-supplied path with Windows backslashes read as separators."""
    return value.replace("\\", "/") if os.name == "nt" else value


def _notebook_path(value: Any, root: Path, tool: str) -> tuple[Path, str]:
    """The notebook's resolved path and display name: ``value`` joined to
    ``root``, symlinks and ``..`` resolved before the containment check, so a
    path outside the working tree is refused rather than read or written."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{tool}: path must be a non-empty file path")
    shown = _input_path(value)
    base = root.resolve()
    path = (base / shown).resolve()
    if not path.is_relative_to(base):
        raise ValueError(
            f"{tool}: {shown} is outside the working tree {base.as_posix()}"
        )
    return path, shown


def _load(path: Path, shown: str) -> dict[str, Any]:
    """The notebook parsed as a JSON object, or a refusal naming the file when
    it is over the size limit, does not parse, or is not shaped like a
    notebook."""
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        raise ValueError(f"{shown}: no such notebook file") from None
    except OSError as exc:
        raise ValueError(f"{shown}: cannot read notebook: {exc}") from exc
    if size > _NOTEBOOK_BYTES:
        raise ValueError(
            f"{shown} is {size} bytes — over the {_NOTEBOOK_BYTES}-byte limit "
            "the notebook tools apply; read it with a shell command "
            "(head, tail, sed -n)"
        )
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ValueError(f"{shown}: no such notebook file") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"{shown}: cannot read notebook: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"{shown}: does not parse as a notebook: invalid JSON ({exc})"
        ) from exc
    _check_shape(data, shown)
    return data


def _check_shape(data: Any, shown: str) -> None:
    """Refuse a JSON document that is not shaped like a notebook: an object
    whose ``cells`` is a list of objects with a string ``cell_type`` and a
    string-or-string-list ``source``."""
    if not isinstance(data, dict):
        raise ValueError(f"{shown}: does not parse as a notebook: top level is not a JSON object")
    cells = data.get("cells")
    if not isinstance(cells, list):
        raise ValueError(f"{shown}: does not parse as a notebook: no cells list")
    for index, cell in enumerate(cells):
        if not isinstance(cell, dict):
            raise ValueError(f"{shown}: does not parse as a notebook: cell {index} is not an object")
        if not isinstance(cell.get("cell_type"), str):
            raise ValueError(
                f"{shown}: does not parse as a notebook: cell {index} has no cell_type string"
            )
        source = cell.get("source", "")
        if not (isinstance(source, str) or (isinstance(source, list) and all(isinstance(part, str) for part in source))):
            raise ValueError(
                f"{shown}: does not parse as a notebook: cell {index} source is not text"
            )


def _source_text(cell: Mapping[str, Any]) -> str:
    """A cell's source as one string: the joined array the notebook format
    stores, or the string a hand-written cell may carry."""
    source = cell.get("source", "")
    if isinstance(source, list):
        return "".join(str(part) for part in source)
    return str(source)


def _cell_lines(source: str) -> list[str]:
    """``source`` in the notebook's on-disk array form: one line per element,
    the trailing newline kept on the line it ends."""
    return source.splitlines(keepends=True) if source else []


def _output_summary(cell: Mapping[str, Any]) -> str:
    """One line describing a cell's outputs, or ``""`` when it has none."""
    if cell.get("cell_type") != "code":
        return ""
    outputs = cell.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        return ""
    kinds: list[str] = []
    for output in outputs:
        kind = output.get("output_type", "output") if isinstance(output, dict) else "output"
        kinds.append(str(kind))
    counts: dict[str, int] = {}
    for kind in kinds:
        counts[kind] = counts.get(kind, 0) + 1
    return "outputs: " + ", ".join(f"{count} {kind}" for kind, count in counts.items())


def _render_cell(index: int, cell: Mapping[str, Any]) -> str:
    header = f"# [{index}] {cell.get('cell_type', 'cell')}"
    text = _source_text(cell)
    body = f"{header}\n{text}" if text else header
    summary = _output_summary(cell)
    if summary:
        body += f"\n({summary})"
    return body


def _cell_index(value: Any, count: int, tool: str, *, insert: bool = False) -> int:
    """The cell index ``value`` names, checked against ``count`` cells.

    For an insert, ``after`` may be ``-1`` to prepend, or an existing cell
    index to place the new cell right after it; for other actions ``cell``
    must name an existing cell."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{tool}: cell must be an integer index; got {value!r}")
    if insert:
        if value == -1:
            return value
        if 0 <= value < count:
            return value
        raise ValueError(
            f"{tool}: after must be -1 or a cell index 0..{count - 1}; got {value}"
        )
    if 0 <= value < count:
        return value
    raise ValueError(f"{tool}: cell {value} is out of range; the notebook has {count} cells (0..{count - 1})")


class NotebookRead:
    """``notebook_read``: a notebook's cells, or one cell's source."""

    name = "notebook_read"
    read_only = True
    description = (
        "Read a Jupyter notebook (.ipynb) as cells instead of raw JSON. With "
        "no cell, renders every cell as '# [n] <type>' followed by its source "
        "and a one-line output summary; with cell, returns that cell's source "
        "only. Files over 1 MB are refused; the full render is clipped past "
        "262144 characters. Use this for .ipynb files instead of read_file."
    )
    parameters: Mapping[str, Any] = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "notebook path relative to the working tree (absolute allowed); must resolve inside the working tree",
            },
            "cell": {
                "type": "integer",
                "description": "0-based cell index; when given, return that cell's source only",
            },
        },
        "required": ["path"],
    }

    def __init__(self, root: Path) -> None:
        self._root = root

    async def run(self, arguments: Mapping[str, Any]) -> str:
        path, shown = _notebook_path(arguments.get("path"), self._root, "notebook_read")
        return await anyio.to_thread.run_sync(self._read, path, shown, arguments.get("cell"))

    def _read(self, path: Path, shown: str, cell: Any) -> str:
        data = _load(path, shown)
        cells = data["cells"]
        if cell is None:
            text = "\n\n".join(
                _render_cell(index, item) for index, item in enumerate(cells)
            )
            if len(text) > _RENDER_LIMIT:
                return (
                    text[:_RENDER_LIMIT]
                    + f"\n… (clipped at the {_RENDER_LIMIT}-character render limit)"
                )
            return text
        index = _cell_index(cell, len(cells), "notebook_read")
        return _source_text(cells[index])


class NotebookEdit:
    """``notebook_edit``: replace, insert or delete one cell in place.

    The notebook is re-serialized with every other field preserved (outputs,
    execution counts, ids, metadata) and written atomically; a file that does
    not parse as a notebook is refused and left untouched."""

    name = "notebook_edit"
    read_only = False
    description = (
        "Edit a Jupyter notebook (.ipynb) cell by cell. Actions: "
        "replace_source replaces the source of cell with source; insert adds "
        "a new code cell with source after cell (or after after when given; "
        "-1 prepends); delete removes cell. Every other field (outputs, "
        "execution counts, ids, metadata) is preserved and the file is "
        "written atomically. Use this for .ipynb files instead of edit_file."
    )
    parameters: Mapping[str, Any] = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "notebook path relative to the working tree (absolute allowed); must resolve inside the working tree",
            },
            "cell": {
                "type": "integer",
                "description": "0-based target cell index; insert places the new cell after it unless after is given",
            },
            "action": {
                "type": "string",
                "enum": list(_ACTIONS),
                "description": "replace_source, insert, or delete",
            },
            "source": {
                "type": "string",
                "description": "the new cell source, for replace_source and insert",
            },
            "after": {
                "type": "integer",
                "description": "insert only: place the new cell after this 0-based cell index; -1 prepends",
            },
        },
        "required": ["path", "cell", "action"],
    }

    def __init__(self, root: Path) -> None:
        self._root = root

    async def run(self, arguments: Mapping[str, Any]) -> str:
        path, shown = _notebook_path(arguments.get("path"), self._root, "notebook_edit")
        action = arguments.get("action")
        if not isinstance(action, str) or action not in _ACTIONS:
            raise ValueError(
                f"notebook_edit: action must be one of {', '.join(_ACTIONS)}; got {action!r}"
            )
        return await anyio.to_thread.run_sync(
            self._edit, path, shown, action, dict(arguments)
        )

    def _edit(
        self, path: Path, shown: str, action: str, arguments: Mapping[str, Any]
    ) -> str:
        with _path_lock(path):
            data = _load(path, shown)
            cells = data["cells"]
            source = arguments.get("source")
            if action == "insert":
                if not isinstance(source, str):
                    raise ValueError(
                        "notebook_edit: insert needs source as a string"
                    )
                anchor = arguments["after"] if "after" in arguments else arguments.get("cell")
                if anchor is None:
                    raise ValueError(
                        "notebook_edit: insert needs after (-1 prepends) or cell to place the new cell after"
                    )
                after = _cell_index(anchor, len(cells), "notebook_edit", insert=True)
                new_cell = {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": _cell_lines(source),
                }
                cells.insert(after + 1, new_cell)
                message = f"inserted a code cell at index {after + 1}"
            else:
                cell = arguments.get("cell")
                if cell is None:
                    raise ValueError(f"notebook_edit: {action} needs cell")
                index = _cell_index(cell, len(cells), "notebook_edit")
                if action == "delete":
                    del cells[index]
                    message = f"deleted cell {index}"
                else:
                    if not isinstance(source, str):
                        raise ValueError(
                            "notebook_edit: replace_source needs source as a string"
                        )
                    cells[index]["source"] = _cell_lines(source)
                    message = f"replaced the source of cell {index}"
            payload = json.dumps(data, ensure_ascii=False, indent=1) + "\n"
            atomic_write_bytes(path, payload.encode("utf-8"))
        return f"notebook_edit: {message} in {shown} ({len(cells)} cells)"


class Notebook(ToolPlugin):
    """Provides ``notebook_read`` and ``notebook_edit`` through the tools
    extension point, and their guidance line while either tool is present."""

    def __init__(self) -> None:
        self._assembly_root: Path | None = None
        self._tools: dict[tuple[str, str], tuple[Tool, ...]] = {}

    async def setup(self, ctx: Context) -> None:
        await super().setup(ctx)
        root = getattr(ctx, "root", None)
        self._assembly_root = Path(root) if root is not None else None
        self._tools = {}

    @hookimpl
    def tools(self, session: Session) -> Iterable[Tool]:
        root = working_root(session.cwd, self._assembly_root)
        key = (root.as_posix(), session.id)
        cached = self._tools.get(key)
        if cached is not None:
            return cached
        built: tuple[Tool, ...] = (NotebookRead(root), NotebookEdit(root))
        self._tools[key] = built
        return built

    @hookimpl
    def tool_guidance(self, tools: Collection[str]) -> Iterable[str]:
        """The guidance line while either notebook tool is in the effective
        toolset."""
        if "notebook_read" in tools or "notebook_edit" in tools:
            return _GUIDANCE
        return ()
