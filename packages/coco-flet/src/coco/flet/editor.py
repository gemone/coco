"""Project file tree and editable text/diff view for the Flet workspace."""

from __future__ import annotations

import difflib
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import flet as ft
from coco.flet.code_editor import (
    CodeEditor,
    CodeLanguage,
    CustomCodeTheme,
    GutterStyle,
    Issue,
    IssueType,
    NoteMarker,
)
from coco.flet import components, icons, widgets
from coco.flet.i18n import t
from coco.flet.render import diff_block, markdown, style_markdown

_MONO = "monospace"
_IGNORED_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".idea",
    ".vscode",
    "dist",
    "build",
}
_MAX_FILE_BYTES = 2_000_000
_MAX_TREE_ROWS = 500
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp"}
_MARKDOWN_SUFFIXES = {".md", ".markdown", ".mdown", ".mkd"}


def _editor_labels() -> dict[str, str]:
    """Localized labels passed to the Flutter code editor extension."""
    return {
        "add_note_tooltip": t("添加笔记 (Ctrl+Alt+N)"),
        "note_chip": t("笔记"),
        "add_note_hint": t("添加笔记 · Ctrl+Alt+N"),
        "note_heading": t("笔记 · {line}"),
        "note_hint": t("写笔记…"),
        "note_validation": t("请输入笔记内容"),
        "cancel": t("取消"),
        "save_note": t("保存笔记"),
        "save_send": t("保存并发送"),
        "add_note": t("添加笔记"),
    }


def _is_markdown(path: str | Path) -> bool:
    """Whether the file is a Markdown document with a rendered preview."""
    return Path(path).suffix.lower() in _MARKDOWN_SUFFIXES


@dataclass
class FileBuffer:
    """One opened text file with its last-saved baseline for saving/diffing."""

    path: Path
    root: Path
    original: str
    content: str
    error: str | None = None

    @property
    def relative(self) -> str:
        try:
            return str(self.path.resolve().relative_to(self.root.resolve()))
        except (OSError, ValueError):
            return str(self.path)

    @property
    def dirty(self) -> bool:
        return self.error is None and self.content != self.original

    def save(self) -> bool:
        if self.error is not None and not self.content:
            return False
        try:
            self.path.write_text(self.content, encoding="utf-8")
        except OSError as exc:
            self.error = t("保存失败: {exc}", exc=exc)
            return False
        self.original = self.content
        self.error = None
        return True

    def diff(self) -> str:
        if self.error is not None:
            return ""
        return "\n".join(
            difflib.unified_diff(
                self.original.splitlines(),
                self.content.splitlines(),
                fromfile=f"a/{self.relative}",
                tofile=f"b/{self.relative}",
                lineterm="",
            )
        )


@dataclass
class Annotation:
    """One code annotation attached to a line/range of a file."""

    id: str
    path: str
    relative: str
    line: int
    end_line: int
    start_column: int
    end_column: int
    quoted: str
    note: str
    start_offset: int | None = None
    end_offset: int | None = None

    @property
    def line_label(self) -> str:
        if self.end_line > self.line:
            return f"L{self.line}-L{self.end_line}"
        return f"L{self.line}"

    def selection_offsets(self, source: str) -> tuple[int, int]:
        """Character offsets of the annotated range in *source*."""
        length = len(source)
        if self.start_offset is not None and self.end_offset is not None:
            start = max(0, min(self.start_offset, length))
            end = max(0, min(self.end_offset, length))
            if end < start:
                start, end = end, start
            if end == start and self.quoted.strip():
                line_start = source.rfind("\n", 0, start) + 1
                line_end = source.find("\n", start)
                if line_end < 0:
                    line_end = length
                if source[line_start:line_end].rstrip("\r") == self.quoted.strip():
                    return line_start, line_end
            return start, end
        starts = [0]
        for index, char in enumerate(source):
            if char == "\n":
                starts.append(index + 1)
        if not starts:
            starts = [0]
        line_index = max(0, min(self.line - 1, len(starts) - 1))
        end_index = max(0, min(self.end_line - 1, len(starts) - 1))
        start = max(0, min(starts[line_index] + max(0, self.start_column - 1), length))
        if end_index > line_index or self.end_column > self.start_column:
            end = max(0, min(starts[end_index] + self.end_column, length))
        else:
            end = start
        if end < start:
            start, end = end, start
        return start, end

    def to_record(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_record(cls, raw: Mapping[str, Any]) -> Annotation | None:
        try:
            path = str(raw.get("path", ""))
            if not path:
                return None
            start_offset = raw.get("start_offset")
            end_offset = raw.get("end_offset")
            return cls(
                id=str(raw.get("id", "")) or uuid.uuid4().hex[:10],
                path=path,
                relative=str(raw.get("relative", "")),
                line=max(1, int(raw.get("line", 1))),
                end_line=max(1, int(raw.get("end_line", raw.get("line", 1)))),
                start_column=max(1, int(raw.get("start_column", 1))),
                end_column=max(1, int(raw.get("end_column", 1))),
                quoted=str(raw.get("quoted", "")),
                note=str(raw.get("note", "")),
                start_offset=None if start_offset is None else int(start_offset),
                end_offset=None if end_offset is None else int(end_offset),
            )
        except (TypeError, ValueError):
            return None

    def format_message(self, relative: str | None = None) -> str:
        target = relative or self.relative
        parts = [
            t(
                "代码注解 · {target} · {line}",
                target=target,
                line=self.line_label,
            )
        ]
        quoted = self.quoted.strip()
        if quoted:
            parts.append(
                t(
                    "选中代码:\n```\n{quoted}\n```",
                    quoted=quoted.rstrip("\n"),
                )
            )
        parts.append(t("注解: {note}", note=self.note.strip()))
        return "\n".join(parts)


class NotesStore:
    """Cross-file note storage shared by editor views and the notes sidebar."""

    def __init__(
        self,
        records: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    ) -> None:
        self._by_path: dict[str, list[Annotation]] = {}
        if records:
            for path, items in records.items():
                notes: list[Annotation] = []
                for item in items:
                    note = Annotation.from_record(item)
                    if note is not None:
                        notes.append(note)
                if notes:
                    self._by_path[str(path)] = notes

    def notes_for(self, path: str) -> list[Annotation]:
        return self._by_path.setdefault(path, [])

    def all_notes(self) -> list[Annotation]:
        return [note for notes in self._by_path.values() for note in notes]

    def paths(self) -> list[str]:
        return [path for path, notes in self._by_path.items() if notes]

    def selected(self, ids: set[str]) -> list[Annotation]:
        return [note for note in self.all_notes() if note.id in ids]

    def find(self, note_id: str) -> tuple[str, Annotation] | None:
        for path, notes in self._by_path.items():
            for note in notes:
                if note.id == note_id:
                    return path, note
        return None

    def remove_ids(self, ids: set[str]) -> bool:
        changed = False
        for path in list(self._by_path):
            notes = self._by_path[path]
            kept = [item for item in notes if item.id not in ids]
            if len(kept) != len(notes):
                notes[:] = kept
                changed = True
            if not notes:
                self._by_path.pop(path, None)
        return changed

    def clear(self) -> bool:
        if not any(self._by_path.values()):
            return False
        for notes in self._by_path.values():
            notes[:] = []
        self._by_path.clear()
        return True

    def drop_paths(self, predicate: Callable[[str], bool]) -> bool:
        changed = False
        for path in list(self._by_path):
            if predicate(path):
                notes = self._by_path.pop(path)
                notes[:] = []
                changed = True
        return changed

    def remap(self, mapping: Callable[[str], str]) -> None:
        new_by_path: dict[str, list[Annotation]] = {}
        for path, notes in self._by_path.items():
            new_path = mapping(path)
            for note in notes:
                note.path = mapping(note.path)
            if new_path in new_by_path:
                new_by_path[new_path].extend(notes)
            else:
                new_by_path[new_path] = notes
        self._by_path = new_by_path

    def records(self) -> dict[str, list[dict[str, Any]]]:
        return {
            path: [note.to_record() for note in notes]
            for path, notes in self._by_path.items()
            if notes
        }


def session_targets(controller: Any) -> tuple[tuple[str, str], ...]:
    """Live sessions as ``(runtime, label)`` pairs, active session first."""
    views = getattr(controller, "views", {})
    order = list(getattr(controller, "runtime_order", ()) or ())
    active = getattr(controller, "active_runtime", None)
    if active in order:
        order.remove(active)
        order.insert(0, active)
    raw: list[tuple[str, str, str, str]] = []
    for runtime in order:
        if runtime not in views:
            continue
        title = runtime
        project = ""
        session = ""
        summary_fn = getattr(controller, "summary", None)
        if callable(summary_fn):
            try:
                summary = summary_fn(runtime)
            except Exception:
                summary = None
            if summary is not None:
                title = getattr(summary, "title", "") or runtime
                project = getattr(summary, "project_name", "") or ""
                session = getattr(summary, "session", "") or ""
        label = f"{project} · {title}" if project and title != project else title
        raw.append((runtime, label, session, runtime))
    counts: dict[str, int] = {}
    for _, label, _session, _runtime in raw:
        counts[label] = counts.get(label, 0) + 1
    targets: list[tuple[str, str]] = []
    for runtime, label, session, fallback in raw:
        if counts[label] > 1:
            suffix = session[:8] if session else fallback
            label = f"{label} · {suffix}"
        targets.append((runtime, label))
    return tuple(targets)


def annotation_send_control(
    annotations: Sequence[Annotation],
    controller: Any,
    on_send: Callable[[list[Annotation], str | None], Any],
    label: str,
    tokens: Any,
    *,
    compact: bool = True,
    primary: bool = False,
) -> ft.Control:
    """A flat send button, or an anchored session picker when several exist."""
    items = list(annotations)
    targets = session_targets(controller)
    if len(targets) <= 1:
        target = targets[0][0] if targets else None
        return widgets.flat_button(
            label,
            None if not items else (lambda: on_send(items, target)),
            tokens,
            compact=compact,
            primary=primary,
            disabled=not items,
            tooltip=t("把笔记放入目标会话输入框"),
        )
    content = ft.Container(
        content=ft.Row(
            controls=[
                ft.Text(
                    label,
                    size=11 if compact else 11.5,
                    weight=ft.FontWeight.W_500,
                    color=tokens.bg_base if primary else tokens.text_primary,
                )
            ],
            spacing=0,
            tight=True,
            alignment=ft.MainAxisAlignment.CENTER,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
        height=22 if compact else 26,
        padding=ft.Padding.symmetric(horizontal=7 if compact else 9),
        bgcolor=tokens.accent if primary else tokens.bg_raised,
        border=ft.Border.all(1, tokens.accent if primary else tokens.line_subtle),
        border_radius=5 if compact else 6,
        tooltip=t("选择目标会话"),
    )
    menu_items = [
        (
            session_label,
            lambda rid=runtime: on_send(items, rid),
        )
        for runtime, session_label in targets
    ]
    return widgets.popup_menu(
        menu_items,
        tokens,
        tooltip=t("选择目标会话"),
        content=content,
    )


def project_root_for(controller: Any, path: str | Path) -> Path | None:
    """The registered project root containing *path*, if any."""
    try:
        resolved = Path(path).resolve()
    except OSError:
        return None
    for entry in controller.registry.projects:
        try:
            root = Path(entry.root).resolve()
        except OSError:
            continue
        if resolved == root or root in resolved.parents:
            return root
    return None


def load_buffer(controller: Any, path: str) -> FileBuffer:
    file_path = Path(path)
    root = project_root_for(controller, file_path)
    if root is None:
        return FileBuffer(
            file_path, file_path.parent, "", "", t("文件不在已注册项目目录内")
        )
    try:
        if not file_path.exists():
            raise FileNotFoundError(t("文件不存在"))
        if file_path.is_dir():
            raise IsADirectoryError(t("不是文件"))
        if file_path.stat().st_size > _MAX_FILE_BYTES:
            raise ValueError(t("文件过大, 无法在编辑器中打开"))
        raw = file_path.read_bytes()
    except (OSError, ValueError) as exc:
        return FileBuffer(file_path, root, "", "", t("无法打开: {exc}", exc=exc))
    if b"\x00" in raw:
        return FileBuffer(file_path, root, "", "", t("二进制文件不支持文本编辑"))
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return FileBuffer(file_path, root, "", "", t("文件不是 UTF-8 文本"))
    return FileBuffer(file_path, root, text, text)


def _entry_row(
    *,
    icon_name: str,
    label: str,
    depth: int,
    tokens: Any,
    active: bool = False,
    muted: bool = False,
    dirty: bool = False,
    actions: list[ft.Control] | None = None,
    on_click: Callable[[], None] | None = None,
) -> ft.Container:
    controls: list[ft.Control] = [
        icons.glyph(
            icon_name,
            size=11,
            color=tokens.accent if active else tokens.text_tertiary,
            width=12,
        ),
        ft.Text(
            label,
            size=11.5,
            weight=ft.FontWeight.W_500 if active else ft.FontWeight.W_400,
            color=(
                tokens.accent
                if active
                else (tokens.text_tertiary if muted else tokens.text_secondary)
            ),
            expand=True,
            overflow=ft.TextOverflow.ELLIPSIS,
        ),
    ]
    if dirty:
        controls.append(
            ft.Container(
                width=6,
                height=6,
                border_radius=3,
                bgcolor=tokens.warn,
            )
        )
    if actions:
        controls.extend(actions)
    return ft.Container(
        content=ft.Row(controls=controls, spacing=5),
        height=26,
        padding=ft.Padding.only(left=8 + depth * 12, right=8),
        border_radius=4,
        border=ft.Border.only(
            left=ft.BorderSide(2, tokens.accent if active else "#00000000")
        ),
        bgcolor=ft.Colors.with_opacity(0.12, tokens.accent) if active else None,
        on_click=(lambda _e: on_click()) if on_click is not None else None,
    )


def _file_drag_row(
    row: ft.Container,
    path: str,
    label: str,
    tokens: Any,
) -> ft.Draggable:
    """Wrap one file tree row as a workspace drag source."""
    feedback = ft.Container(
        content=ft.Text(label, size=11, color=tokens.text_primary),
        width=140,
        height=26,
        alignment=ft.Alignment.CENTER,
        bgcolor=tokens.bg_raised,
        border=ft.Border.all(1, tokens.accent),
        border_radius=6,
        opacity=0.92,
    )
    return ft.Draggable(
        group="workspace",
        data=f"file:{path}",
        content=row,
        content_feedback=feedback,
        max_simultaneous_drags=1,
    )


def file_tree_controls(
    controller: Any,
    tokens: Any,
    *,
    collapsed: set[str],
    dirty_files: set[str],
    on_toggle_dir: Callable[[str], None],
    on_open_file: Callable[[str], None],
    on_refresh: Callable[[], None] | None = None,
    on_new_file: Callable[[], None] | None = None,
    on_new_folder: Callable[[], None] | None = None,
    on_rename: Callable[[str], None] | None = None,
    on_delete: Callable[[str], None] | None = None,
) -> list[ft.Control]:
    """Project file explorer rows for the sidebar's files mode."""
    entry = controller.active_project_entry()
    if entry is None:
        return [ft.Text(t("暂无项目"), size=11.5, color=tokens.text_tertiary)]
    try:
        root = Path(entry.root).resolve()
    except OSError:
        return [ft.Text(t("项目目录不可读"), size=11.5, color=tokens.error)]
    controls: list[ft.Control] = [
        ft.Container(
            content=ft.Row(
                controls=[
                    ft.Container(width=7, height=7, border_radius=4, bgcolor=tokens.accent),
                    ft.Text(
                        entry.name,
                        size=11.5,
                        weight=ft.FontWeight.W_600,
                        color=tokens.text_primary,
                        expand=True,
                        overflow=ft.TextOverflow.ELLIPSIS,
                    ),
                    widgets.icon_button(
                        "new_file",
                        on_new_file,
                        tokens,
                        tooltip=t("新建文件"),
                        size=13,
                    ),
                    widgets.icon_button(
                        "new_folder",
                        on_new_folder,
                        tokens,
                        tooltip=t("新建文件夹"),
                        size=13,
                    ),
                    widgets.icon_button(
                        "refresh",
                        on_refresh,
                        tokens,
                        tooltip=t("刷新文件"),
                        size=13,
                    ),
                ],
                spacing=6,
            ),
            height=28,
            padding=ft.Padding.only(left=8, right=2),
        )
    ]
    rows: list[ft.Control] = []
    count = 0
    rename_cb = cast(Callable[[str], None], on_rename)
    delete_cb = cast(Callable[[str], None], on_delete)

    def walk(directory: Path, depth: int) -> None:
        nonlocal count
        try:
            items = sorted(
                directory.iterdir(),
                key=lambda item: (not item.is_dir(), item.name.lower()),
            )
        except OSError:
            return
        for item in items:
            if count >= _MAX_TREE_ROWS:
                rows.append(
                    ft.Container(
                        content=ft.Text(t("… 目录过大, 仅显示部分文件"), size=10.5, color=tokens.text_tertiary),
                        padding=ft.Padding.only(left=14 + depth * 12, top=3, bottom=3),
                    )
                )
                return
            if item.is_symlink():
                continue
            if item.is_dir():
                if item.name in _IGNORED_DIRS or item.name.startswith("."):
                    continue
                count += 1
                key = str(item)
                is_collapsed = key in collapsed
                folder_actions: list[ft.Control] = []
                if on_rename is not None:
                    folder_actions.append(
                        widgets.icon_button(
                            "rename",
                            lambda key=key: rename_cb(key),
                            tokens,
                            tooltip=t("重命名目录"),
                            size=11,
                        )
                    )
                if on_delete is not None:
                    folder_actions.append(
                        widgets.icon_button(
                            "delete",
                            lambda key=key: delete_cb(key),
                            tokens,
                            tooltip=t("删除目录"),
                            size=11,
                        )
                    )
                rows.append(
                    _entry_row(
                        icon_name="folder_closed" if is_collapsed else "folder_open",
                        label=item.name,
                        depth=depth,
                        tokens=tokens,
                        actions=folder_actions,
                        on_click=lambda key=key: on_toggle_dir(key),
                    )
                )
                if not is_collapsed:
                    walk(item, depth + 1)
            else:
                count += 1
                key = str(item)
                file_actions: list[ft.Control] = []
                if on_rename is not None:
                    file_actions.append(
                        widgets.icon_button(
                            "rename",
                            lambda key=key: rename_cb(key),
                            tokens,
                            tooltip=t("重命名文件"),
                            size=11,
                        )
                    )
                if on_delete is not None:
                    file_actions.append(
                        widgets.icon_button(
                            "delete",
                            lambda key=key: delete_cb(key),
                            tokens,
                            tooltip=t("删除文件"),
                            size=11,
                        )
                    )
                row = _entry_row(
                    icon_name="file",
                    label=item.name,
                    depth=depth,
                    tokens=tokens,
                    active=controller.active_file == key,
                    dirty=key in dirty_files,
                    actions=file_actions,
                    on_click=lambda key=key: on_open_file(key),
                )
                rows.append(_file_drag_row(row, key, item.name, tokens))

    walk(root, 0)
    if not rows:
        rows.append(
            ft.Container(
                content=ft.Text(t("空目录"), size=11, color=tokens.text_tertiary),
                padding=ft.Padding.only(left=14, top=4, bottom=4),
            )
        )
    controls.extend(rows)
    return controls


def _resolve_inside(root: Path, relative: str) -> Path:
    raw = relative.strip()
    if not raw:
        raise ValueError(t("路径不能为空"))
    candidate = Path(raw)
    if candidate.is_absolute():
        raise ValueError(t("请输入项目内的相对路径"))
    resolved_root = root.resolve()
    resolved = (resolved_root / candidate).resolve()
    if resolved == resolved_root or resolved_root not in resolved.parents:
        raise ValueError(t("路径超出项目目录"))
    return resolved


def project_relative(root: Path, path: Path | str) -> str:
    resolved_root = root.resolve()
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(resolved_root).as_posix()
    except ValueError:
        return str(resolved)


def create_project_file(root: Path, relative: str) -> Path:
    target = _resolve_inside(root, relative)
    if target.exists():
        raise ValueError(t("已存在: {relative}", relative=relative.strip()))
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8"):
        pass
    return target


def create_project_directory(root: Path, relative: str) -> Path:
    target = _resolve_inside(root, relative)
    if target.exists():
        raise ValueError(t("已存在: {relative}", relative=relative.strip()))
    target.mkdir(parents=True)
    return target


def rename_project_entry(root: Path, source: Path | str, relative: str) -> Path:
    resolved_root = root.resolve()
    original = Path(source).resolve()
    if resolved_root not in original.parents:
        raise ValueError(t("源路径不在项目目录内"))
    if not original.exists():
        raise FileNotFoundError(t("路径不存在: {path}", path=original))
    target = _resolve_inside(root, relative)
    if target == original:
        return original
    if target.exists():
        raise ValueError(t("已存在: {relative}", relative=relative.strip()))
    target.parent.mkdir(parents=True, exist_ok=True)
    original.rename(target)
    return target


def delete_project_entry(root: Path, target: Path | str) -> None:
    resolved_root = root.resolve()
    resolved = Path(target).resolve()
    if resolved == resolved_root or resolved_root not in resolved.parents:
        raise ValueError(t("不能删除项目根目录或项目外路径"))
    if not resolved.exists():
        raise FileNotFoundError(t("路径不存在: {path}", path=resolved))
    if resolved.is_dir():
        if any(resolved.iterdir()):
            raise ValueError(t("目录非空; 仅支持删除空目录"))
        resolved.rmdir()
    else:
        resolved.unlink()


def project_files(root: Path, *, limit: int = 4000) -> tuple[str, ...]:
    """Project-relative POSIX paths used for composer ``@`` completion."""
    found: list[str] = []

    def walk(directory: Path, prefix: str) -> None:
        if len(found) >= limit:
            return
        try:
            items = sorted(directory.iterdir(), key=lambda item: item.name.lower())
        except OSError:
            return
        for item in items:
            if len(found) >= limit:
                return
            if item.is_symlink():
                continue
            if item.is_dir():
                if item.name in _IGNORED_DIRS or item.name.startswith("."):
                    continue
                walk(item, f"{prefix}{item.name}/")
            elif item.is_file():
                found.append(f"{prefix}{item.name}")

    walk(root, "")
    found.sort(key=lambda path: (path.count("/"), path.lower()))
    return tuple(found)


def project_images(root: Path, *, limit: int = 200) -> tuple[str, ...]:
    """Project-relative supported image paths for the attachment picker."""
    found: list[str] = []

    def walk(directory: Path, prefix: str) -> None:
        if len(found) >= limit:
            return
        try:
            items = sorted(directory.iterdir(), key=lambda item: item.name.lower())
        except OSError:
            return
        for item in items:
            if len(found) >= limit:
                return
            if item.is_symlink():
                continue
            if item.is_dir():
                if item.name in _IGNORED_DIRS:
                    continue
                walk(item, f"{prefix}{item.name}/")
            elif item.is_file() and item.suffix.lower() in _IMAGE_SUFFIXES:
                found.append(f"{prefix}{item.name}")

    walk(root, "")
    found.sort(key=str.lower)
    return tuple(found[:limit])


_FONT_SIZE = 12.5
_GUTTER_WIDTH = 64
_GUTTER_GAP = 14

_LANGUAGE_BY_SUFFIX: dict[str, CodeLanguage] = {
    ".py": CodeLanguage.PYTHON,
    ".pyi": CodeLanguage.PYTHON,
    ".js": CodeLanguage.JAVASCRIPT,
    ".mjs": CodeLanguage.JAVASCRIPT,
    ".cjs": CodeLanguage.JAVASCRIPT,
    ".jsx": CodeLanguage.JAVASCRIPT,
    ".ts": CodeLanguage.TYPESCRIPT,
    ".tsx": CodeLanguage.TYPESCRIPT,
    ".rs": CodeLanguage.RUST,
    ".c": CodeLanguage.CPP,
    ".h": CodeLanguage.CPP,
    ".cc": CodeLanguage.CPP,
    ".cpp": CodeLanguage.CPP,
    ".cxx": CodeLanguage.CPP,
    ".hpp": CodeLanguage.CPP,
    ".hh": CodeLanguage.CPP,
    ".go": CodeLanguage.GO,
    ".java": CodeLanguage.JAVA,
    ".kt": CodeLanguage.KOTLIN,
    ".rb": CodeLanguage.RUBY,
    ".php": CodeLanguage.PHP,
    ".cs": CodeLanguage.CS,
    ".json": CodeLanguage.JSON,
    ".yaml": CodeLanguage.YAML,
    ".yml": CodeLanguage.YAML,
    ".md": CodeLanguage.MARKDOWN,
    ".html": CodeLanguage.XML,
    ".htm": CodeLanguage.XML,
    ".xml": CodeLanguage.XML,
    ".css": CodeLanguage.CSS,
    ".sql": CodeLanguage.SQL,
    ".sh": CodeLanguage.BASH,
    ".bash": CodeLanguage.BASH,
    ".lua": CodeLanguage.LUA,
    ".dart": CodeLanguage.DART,
    ".swift": CodeLanguage.SWIFT,
    ".scala": CodeLanguage.SCALA,
    ".pl": CodeLanguage.PERL,
    ".r": CodeLanguage.R,
}


def _code_language(path: str | Path) -> CodeLanguage:
    return _LANGUAGE_BY_SUFFIX.get(Path(path).suffix.lower(), CodeLanguage.PLAINTEXT)


def _code_theme(tokens: Any) -> CustomCodeTheme:
    return CustomCodeTheme(
        root=ft.TextStyle(
            font_family=_MONO,
            size=_FONT_SIZE,
            color=tokens.text_primary,
            bgcolor=tokens.bg_pane,
        ),
        code=ft.TextStyle(
            font_family=_MONO,
            size=_FONT_SIZE,
            color=tokens.text_primary,
            bgcolor=tokens.bg_pane,
        ),
        keyword=ft.TextStyle(color=tokens.accent, weight=ft.FontWeight.W_600),
        string=ft.TextStyle(color=tokens.ok),
        number=ft.TextStyle(color=tokens.warn),
        comment=ft.TextStyle(color=tokens.text_tertiary, italic=True),
        function=ft.TextStyle(color=tokens.accent),
        class_name=ft.TextStyle(color=tokens.accent, weight=ft.FontWeight.W_600),
        built_in=ft.TextStyle(color=tokens.accent),
        operator=ft.TextStyle(color=tokens.text_secondary),
        variable=ft.TextStyle(color=tokens.text_primary),
    )


def _issue_type(severity: int) -> IssueType:
    if severity == 1:
        return IssueType.ERROR
    if severity == 2:
        return IssueType.WARNING
    return IssueType.INFO


class EditorView:
    """Persistent editor pane for one opened file (edit, diff, save, revert)."""

    def __init__(
        self,
        path: str,
        buffer: FileBuffer,
        controller: Any,
        *,
        tokens_provider: Callable[[], Any] | None = None,
        on_change: Callable[[str, str], None] | None = None,
        on_save: Callable[[str, str], None] | None = None,
        diagnostics_provider: Callable[[str], tuple[Any, ...]] | None = None,
        lsp_status: Callable[[str], str] | None = None,
        on_send_annotation: Callable[[Annotation], Any] | None = None,
        on_send_annotations: Callable[[list[Annotation], str | None], Any] | None = None,
        annotations: list[Annotation] | None = None,
        on_notes_changed: Callable[[], None] | None = None,
        on_close: Callable[[str], Any] | None = None,
    ) -> None:
        self.path = path
        self.buffer = buffer
        self.controller = controller
        self._tokens_provider = tokens_provider
        self.on_change = on_change
        self.on_save = on_save
        self.diagnostics_provider = diagnostics_provider
        self.lsp_status = lsp_status
        self.on_send_annotation = on_send_annotation
        self.on_send_annotations = on_send_annotations
        self._on_notes_changed = on_notes_changed
        self.on_close = on_close
        self.available_width: int | None = None
        self.annotations: list[Annotation] = (
            annotations if annotations is not None else []
        )
        self.selected_annotation_ids: set[str] = set()
        self._selection: ft.TextSelection | None = None
        self._selected_text = ""
        self._diagnostics: tuple[Any, ...] = ()
        self._show_diff = False
        self._show_preview = _is_markdown(path)
        self._issues_sig: tuple[tuple[int, str, str], ...] | None = None
        self._theme_mode: str | None = None
        self._build()

    def set_available_width(self, width: int) -> None:
        self.available_width = max(240, int(width))

    def _available_width(self) -> int:
        if self.available_width is not None:
            return self.available_width
        return max(240, int(self.controller.transcript_width()))

    def _tokens(self) -> Any:
        if self._tokens_provider is not None:
            return self._tokens_provider()
        from coco.flet import theme

        return theme.DARK

    def _build(self) -> None:
        tokens = self._tokens()
        self._header_box = ft.Container(
            height=38,
            padding=ft.Padding.symmetric(horizontal=16),
            border=ft.Border.only(bottom=ft.BorderSide(1, tokens.line_subtle)),
            bgcolor=tokens.bg_pane,
        )
        self._error_banner = ft.Container(visible=False)
        self._editor = CodeEditor(
            value=self.buffer.content,
            language=_code_language(self.path),
            code_theme=_code_theme(tokens),
            text_style=ft.TextStyle(font_family=_MONO, size=_FONT_SIZE),
            padding=ft.Padding.all(16),
            gutter_style=GutterStyle(
                text_style=ft.TextStyle(
                    font_family=_MONO,
                    size=11.5,
                    color=tokens.text_tertiary,
                ),
                background_color=tokens.bg_pane,
                width=_GUTTER_WIDTH,
                margin=_GUTTER_GAP,
                show_errors=True,
                show_folding_handles=False,
                show_line_numbers=True,
            ),
            issues=[],
            notes=[],
            labels=_editor_labels(),
            read_only=False,
            autofocus=False,
            on_change=self._changed,
            on_selection_change=self._selection_changed,
            on_note_submit=self._note_submitted,
        )
        self._editor_box = ft.Container(
            content=self._editor,
            expand=True,
            bgcolor=tokens.bg_pane,
        )
        self._preview_markdown = markdown(
            "",
            code_theme="auto",
            tokens=tokens,
        )
        self._preview_box = ft.Container(
            content=ft.Column(
                controls=[self._preview_markdown],
                spacing=0,
                scroll=ft.ScrollMode.AUTO,
                expand=True,
            ),
            visible=False,
            expand=True,
            bgcolor=tokens.bg_pane,
            padding=ft.Padding.all(16),
        )
        self._diff_box = ft.Container(
            visible=False,
            expand=True,
            bgcolor=tokens.bg_pane,
            padding=ft.Padding.all(16),
        )
        self._annotations_box = ft.Container(visible=False)
        self._diagnostics_box = ft.Container(visible=False)
        self.control = ft.Column(
            controls=[
                self._header_box,
                self._error_banner,
                self._preview_box,
                self._editor_box,
                self._diff_box,
                self._annotations_box,
                self._diagnostics_box,
            ],
            spacing=0,
            expand=True,
        )
        self._theme_mode = tokens.mode
        self.sync()

    def sync(self) -> None:
        tokens = self._tokens()
        buf = self.buffer
        error = buf.error
        width = self._available_width()
        compact = width < 620
        pad = 12 if compact else 16
        self._header_box.padding = ft.Padding.symmetric(horizontal=10 if compact else 16)
        self._diff_box.padding = ft.Padding.all(pad)
        if buf.error is None and self._editor.value != buf.content:
            self._editor.value = buf.content
        self._editor.disabled = error is not None
        self._editor_box.content = self._editor
        self._editor_box.visible = (
            error is None and not self._show_diff and not self._show_preview
        )
        self._preview_box.visible = error is None and self._show_preview and not self._show_diff
        self._preview_box.bgcolor = tokens.bg_pane
        if self._show_preview and self._preview_markdown.value != buf.content:
            preview_source = buf.content if buf.content.strip() else t("_(空文件)_")
            self._preview_markdown.value = preview_source
        self._diff_box.visible = error is None and self._show_diff
        self._editor.padding = ft.Padding.all(pad)
        language = _code_language(self.path)
        if self._editor.language != language:
            self._editor.language = language
        if self._theme_mode != tokens.mode:
            self._theme_mode = tokens.mode
            self._editor.code_theme = _code_theme(tokens)
            self._editor.text_style = ft.TextStyle(
                font_family=_MONO, size=_FONT_SIZE
            )
            style_markdown(
                self._preview_markdown,
                code_theme="auto",
                tokens=tokens,
            )
        self._editor.gutter_style = GutterStyle(
            text_style=ft.TextStyle(
                font_family=_MONO,
                size=11.5,
                color=tokens.text_tertiary,
            ),
            background_color=tokens.bg_pane,
            width=_GUTTER_WIDTH,
            margin=_GUTTER_GAP,
            show_errors=True,
            show_folding_handles=False,
            show_line_numbers=True,
        )
        self._diagnostics = (
            self.diagnostics_provider(self.path)
            if self.diagnostics_provider is not None
            else ()
        )
        self._sync_diagnostics(tokens)
        self._sync_issues()
        self._sync_annotations(tokens)
        if self._show_diff:
            patch = buf.diff()
            self._diff_box.content = ft.Column(
                controls=[
                    diff_block(patch, buf.relative)
                    if patch
                    else ft.Container(
                        content=ft.Text(
                            t("文件没有未保存的修改"),
                            size=12,
                            color=tokens.text_tertiary,
                        ),
                        padding=ft.Padding.only(top=8),
                    )
                ],
                scroll=ft.ScrollMode.AUTO,
                expand=True,
            )
        self._header_box.content = self._header_controls(tokens)
        if error is not None:
            self._error_banner.visible = True
            self._error_banner.content = ft.Container(
                content=ft.Text(error, size=11.5, color=tokens.error, selectable=True),
                bgcolor=ft.Colors.with_opacity(0.10, tokens.error),
                border=ft.Border.only(bottom=ft.BorderSide(1, ft.Colors.with_opacity(0.30, tokens.error))),
                padding=ft.Padding.symmetric(horizontal=16, vertical=7),
            )
        else:
            self._error_banner.visible = False
            self._error_banner.content = None

    def _selection_changed(self, event: Any = None) -> None:
        selection = getattr(event, "selection", None) if event is not None else None
        if selection is None:
            selection = getattr(self._editor, "selection", None)
        if isinstance(selection, ft.TextSelection):
            self._selection = selection
        selected = getattr(event, "selected_text", None)
        if isinstance(selected, str):
            self._selected_text = selected

    @staticmethod
    def _selection_from_payload(data: dict[str, Any]) -> ft.TextSelection | None:
        raw = data.get("selection")
        if isinstance(raw, ft.TextSelection):
            return raw
        if isinstance(raw, dict):
            try:
                return ft.TextSelection(
                    base_offset=int(raw.get("base_offset", 0)),
                    extent_offset=int(raw.get("extent_offset", 0)),
                    directional=bool(raw.get("directional", False)),
                )
            except (TypeError, ValueError):
                return None
        return None

    def _note_submitted(self, event: Any = None) -> None:
        """Save an inline note submitted by the editor's selection card."""
        data = getattr(event, "data", None) if event is not None else None
        if not isinstance(data, dict):
            return
        note = data.get("note")
        if not isinstance(note, str) or not note.strip():
            return
        selection = self._selection_from_payload(data)
        if selection is not None:
            self._selection = selection
            self._editor.selection = selection
        selected = data.get("selected_text")
        if isinstance(selected, str):
            self._selected_text = selected
        annotation = self.add_annotation(note)
        if annotation is None:
            return
        if bool(data.get("send")):
            self._send_annotations([annotation], None)

    def annotation_draft(self) -> dict[str, Any]:
        """The current selection (or cursor line) prepared for annotation."""
        source = self._editor.value
        if not isinstance(source, str):
            source = self.buffer.content
        selection = self._selection or getattr(self._editor, "selection", None)
        start = 0
        end = 0
        if isinstance(selection, ft.TextSelection):
            base = selection.base_offset
            extent = selection.extent_offset
            start = max(0, min(base, extent, len(source)))
            end = max(0, min(max(base, extent), len(source)))
        if end > start:
            quoted = source[start:end]
        elif self._selected_text:
            quoted = self._selected_text
        else:
            line_start = source.rfind("\n", 0, start) + 1
            line_end = source.find("\n", start)
            quoted = source[line_start : len(source) if line_end < 0 else line_end]
        end_anchor = max(start, end - 1) if end > start else start
        line = source.count("\n", 0, start) + 1
        end_line = source.count("\n", 0, end_anchor) + 1
        line_start = source.rfind("\n", 0, start) + 1
        end_line_start = source.rfind("\n", 0, end_anchor) + 1
        return {
            "path": self.path,
            "relative": self.buffer.relative,
            "line": line,
            "end_line": end_line,
            "start_column": start - line_start + 1,
            "end_column": end_anchor - end_line_start + 1,
            "quoted": quoted[:4000],
            "start_offset": start,
            "end_offset": end,
        }

    def _notify_notes_changed(self) -> None:
        if self._on_notes_changed is not None:
            self._on_notes_changed()

    def add_annotation(
        self,
        note: str,
        *,
        draft: dict[str, Any] | None = None,
    ) -> Annotation | None:
        text = note.strip()
        if not text:
            return None
        info = draft or self.annotation_draft()
        start_raw = info.get("start_offset")
        end_raw = info.get("end_offset")
        annotation = Annotation(
            id=uuid.uuid4().hex[:10],
            path=str(info.get("path", self.path)),
            relative=str(info.get("relative", self.buffer.relative)),
            line=int(info.get("line", 1)),
            end_line=int(info.get("end_line", info.get("line", 1))),
            start_column=int(info.get("start_column", 1)),
            end_column=int(info.get("end_column", 1)),
            quoted=str(info.get("quoted", "")),
            note=text,
            start_offset=None if start_raw is None else int(start_raw),
            end_offset=None if end_raw is None else int(end_raw),
        )
        self.annotations.append(annotation)
        self._notify_notes_changed()
        self._sync_annotations(self._tokens())
        self.controller.notify()
        return annotation

    def remove_annotation(self, annotation_id: str) -> None:
        before = len(self.annotations)
        self.annotations[:] = [
            item for item in self.annotations if item.id != annotation_id
        ]
        if len(self.annotations) == before:
            return
        self.selected_annotation_ids.discard(annotation_id)
        self._notify_notes_changed()
        self._sync_annotations(self._tokens())
        self.controller.notify()

    def selected_annotations(self) -> list[Annotation]:
        return [
            item for item in self.annotations if item.id in self.selected_annotation_ids
        ]

    def toggle_annotation_selected(
        self, annotation_id: str, selected: bool | None = None
    ) -> None:
        if not any(item.id == annotation_id for item in self.annotations):
            return
        if selected is None:
            selected = annotation_id not in self.selected_annotation_ids
        before = set(self.selected_annotation_ids)
        if selected:
            self.selected_annotation_ids.add(annotation_id)
        else:
            self.selected_annotation_ids.discard(annotation_id)
        if self.selected_annotation_ids == before:
            return
        self._sync_annotations(self._tokens())
        self.controller.notify()

    def select_all_annotations(self) -> None:
        ids = {item.id for item in self.annotations}
        if ids == self.selected_annotation_ids:
            return
        self.selected_annotation_ids = ids
        self._sync_annotations(self._tokens())
        self.controller.notify()

    def clear_annotation_selection(self) -> None:
        if not self.selected_annotation_ids:
            return
        self.selected_annotation_ids.clear()
        self._sync_annotations(self._tokens())
        self.controller.notify()

    def _toggle_all_annotations(self) -> None:
        if len(self.selected_annotation_ids) == len(self.annotations):
            self.clear_annotation_selection()
        else:
            self.select_all_annotations()

    def remove_selected_annotations(self) -> None:
        if not self.selected_annotation_ids:
            return
        self.annotations[:] = [
            item
            for item in self.annotations
            if item.id not in self.selected_annotation_ids
        ]
        self.selected_annotation_ids.clear()
        self._notify_notes_changed()
        self._sync_annotations(self._tokens())
        self.controller.notify()

    def clear_annotations(self) -> None:
        if not self.annotations:
            return
        self.annotations[:] = []
        self.selected_annotation_ids.clear()
        self._notify_notes_changed()
        self._sync_annotations(self._tokens())
        self.controller.notify()

    def _session_targets(self) -> tuple[tuple[str, str], ...]:
        """Live sessions as ``(runtime, label)`` pairs, active session first."""
        return session_targets(self.controller)

    def _send_annotations(
        self, annotations: list[Annotation], runtime: str | None = None
    ) -> None:
        if not annotations:
            return
        if self.on_send_annotations is not None:
            result = self.on_send_annotations(list(annotations), runtime)
            if result is not False:
                self.controller.notify()
            return
        if self.on_send_annotation is not None:
            for annotation in annotations:
                self.on_send_annotation(annotation)

    def _send_annotation(
        self, annotation_id: str, runtime: str | None = None
    ) -> None:
        annotation = next(
            (item for item in self.annotations if item.id == annotation_id), None
        )
        if annotation is not None:
            self._send_annotations([annotation], runtime)

    def _send_control(
        self,
        annotations: list[Annotation],
        label: str,
        tokens: Any,
        *,
        compact: bool = True,
        primary: bool = False,
    ) -> ft.Control:
        return annotation_send_control(
            annotations,
            self.controller,
            self._send_annotations,
            label,
            tokens,
            compact=compact,
            primary=primary,
        )

    def _sync_annotations(self, tokens: Any) -> None:
        markers = [
            NoteMarker(
                id=item.id,
                line=item.line,
                end_line=item.end_line,
                note=item.note,
                quoted=item.quoted,
                selected=item.id in self.selected_annotation_ids,
            )
            for item in self.annotations
        ]
        if self._editor.notes != markers:
            self._editor.notes = markers
        if not self.annotations:
            self.selected_annotation_ids.clear()
            self._annotations_box.visible = False
            self._annotations_box.content = None
            return
        valid_ids = {item.id for item in self.annotations}
        self.selected_annotation_ids &= valid_ids
        rows: list[ft.Control] = []
        for annotation in self.annotations:
            preview = annotation.quoted.strip().replace("\n", " ⏎ ")
            if len(preview) > 180:
                preview = preview[:177] + "…"
            selected = annotation.id in self.selected_annotation_ids
            rows.append(
                ft.Container(
                    content=ft.Row(
                        controls=[
                            ft.Checkbox(
                                value=selected,
                                on_change=lambda _e, item_id=annotation.id: self.toggle_annotation_selected(
                                    item_id
                                ),
                                active_color=tokens.accent,
                                check_color=tokens.bg_base,
                                width=20,
                                height=20,
                                visual_density=ft.VisualDensity.COMPACT,
                            ),
                            ft.Column(
                                controls=[
                                    ft.Row(
                                        controls=[
                                            components.badge(
                                                annotation.line_label,
                                                tokens,
                                                tone="muted",
                                                size=9.5,
                                                mono=True,
                                            ),
                                            ft.Text(
                                                preview or t("(整行)"),
                                                font_family=_MONO,
                                                size=10.5,
                                                color=tokens.text_tertiary,
                                                expand=True,
                                                max_lines=1,
                                                overflow=ft.TextOverflow.ELLIPSIS,
                                            ),
                                            ft.Text(
                                                annotation.relative,
                                                font_family=_MONO,
                                                size=10,
                                                color=tokens.text_tertiary,
                                                max_lines=1,
                                                overflow=ft.TextOverflow.ELLIPSIS,
                                            ),
                                        ],
                                        spacing=6,
                                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                    ),
                                    ft.Text(
                                        annotation.note,
                                        size=11.5,
                                        color=tokens.text_primary,
                                        selectable=True,
                                    ),
                                ],
                                spacing=3,
                                tight=True,
                                expand=True,
                            ),
                        ],
                        spacing=6,
                        vertical_alignment=ft.CrossAxisAlignment.START,
                    ),
                    bgcolor=tokens.bg_raised,
                    border=ft.Border.all(
                        1,
                        tokens.accent
                        if selected
                        else tokens.line_subtle,
                    ),
                    border_radius=6,
                    padding=8,
                )
            )
        selected_all = len(self.selected_annotation_ids) == len(self.annotations)
        selected_items = self.selected_annotations()
        header = ft.Row(
            controls=[
                ft.Text(
                    t("笔记 · {count}", count=len(self.annotations)),
                    size=10.5,
                    weight=ft.FontWeight.W_600,
                    color=tokens.text_secondary,
                ),
                widgets.flat_button(
                    t("取消全选") if selected_all else t("全选"),
                    self._toggle_all_annotations,
                    tokens,
                    compact=True,
                ),
                widgets.flat_button(
                    t("删除所选"),
                    self.remove_selected_annotations,
                    tokens,
                    compact=True,
                    disabled=not selected_items,
                ),
                widgets.flat_button(
                    t("清空"),
                    self.clear_annotations,
                    tokens,
                    compact=True,
                ),
                self._send_control(
                    selected_items,
                    t("发送所选 {count}", count=len(selected_items))
                    if selected_items
                    else t("发送所选"),
                    tokens,
                    compact=True,
                    primary=bool(selected_items),
                ),
                self._send_control(
                    list(self.annotations),
                    t("发送全部 {count}", count=len(self.annotations)),
                    tokens,
                    compact=True,
                    primary=not selected_items,
                ),
            ],
            spacing=6,
            run_spacing=4,
            wrap=True,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )
        self._annotations_box.content = ft.Container(
            content=ft.Column(
                controls=[
                    header,
                    ft.Column(
                        controls=rows,
                        spacing=6,
                        tight=True,
                        scroll=ft.ScrollMode.AUTO,
                        height=min(len(rows) * 82, 280),
                    ),
                ],
                spacing=6,
                tight=True,
            ),
            bgcolor=tokens.bg_pane,
            border=ft.Border.only(top=ft.BorderSide(1, tokens.line_subtle)),
            padding=ft.Padding.only(left=12, right=12, top=8, bottom=8),
        )
        self._annotations_box.visible = self.buffer.error is None

    def _sync_diagnostics(self, tokens: Any) -> None:
        diagnostics = self._diagnostics
        if not diagnostics:
            self._diagnostics_box.visible = False
            self._diagnostics_box.content = None
            return
        rows: list[ft.Control] = []
        for diagnostic in diagnostics[:20]:
            severity = getattr(diagnostic, "severity", 3)
            color = tokens.error if severity == 1 else (tokens.warn if severity == 2 else tokens.text_secondary)
            rows.append(
                ft.Row(
                    controls=[
                        ft.Text(
                            str(getattr(diagnostic, "line_label", "")),
                            font_family=_MONO,
                            size=11,
                            color=color,
                            width=48,
                        ),
                        ft.Text(
                            str(getattr(diagnostic, "message", "")),
                            size=11.5,
                            color=color,
                            expand=True,
                            overflow=ft.TextOverflow.ELLIPSIS,
                        ),
                    ],
                    spacing=8,
                )
            )
        self._diagnostics_box.content = ft.Container(
            content=ft.Column(
                controls=[
                    ft.Text(
                        t("LSP 诊断 · {count}", count=len(diagnostics)),
                        size=10.5,
                        weight=ft.FontWeight.W_600,
                        color=tokens.text_secondary,
                    ),
                    ft.Column(
                        controls=rows,
                        spacing=2,
                        tight=True,
                        scroll=ft.ScrollMode.AUTO,
                        height=min(len(rows) * 20, 110),
                    ),
                ],
                spacing=4,
                tight=True,
            ),
            bgcolor=tokens.bg_pane,
            border=ft.Border.only(top=ft.BorderSide(1, tokens.line_subtle)),
            padding=ft.Padding.only(left=16, right=16, top=6, bottom=6),
        )
        self._diagnostics_box.visible = True

    def _sync_issues(self) -> None:
        issues: list[Issue] = []
        for diagnostic in self._diagnostics:
            severity = getattr(diagnostic, "severity", 3)
            line = max(0, int(getattr(diagnostic, "line", 0)))
            message = str(getattr(diagnostic, "message", ""))
            issues.append(
                Issue(line=line, message=message, type=_issue_type(severity))
            )
        sig = tuple(
            (item.line, item.message, item.type.value if item.type else "")
            for item in issues
        )
        if sig == self._issues_sig:
            return
        self._issues_sig = sig
        self._editor.issues = issues

    def _header_controls(self, tokens: Any) -> ft.Row:
        buf = self.buffer
        width = self._available_width()
        compact = width < 620
        controls: list[ft.Control] = [
            components.icon_badge("edit", tokens, size=22),
            ft.Text(
                buf.path.name,
                size=12.5,
                weight=ft.FontWeight.W_600,
                color=tokens.text_primary,
                expand=compact,
                overflow=ft.TextOverflow.ELLIPSIS,
            ),
        ]
        if buf.dirty:
            controls.append(components.badge(t("已修改"), tokens, tone="warn"))
        status = self.lsp_status(self.path) if self.lsp_status is not None else ""
        if status and width >= 700:
            controls.append(
                components.badge(status, tokens, tone="muted", size=9.5, mono=True)
            )
        if self._diagnostics and width >= 520:
            errors = sum(
                1 for item in self._diagnostics if getattr(item, "severity", 3) == 1
            )
            controls.append(
                components.badge(
                    t("{count} 诊断", count=len(self._diagnostics)),
                    tokens,
                    tone="error" if errors else "warn",
                    size=9.5,
                    mono=True,
                )
            )
        if not compact:
            controls.append(
                ft.Text(
                    buf.relative,
                    font_family=_MONO,
                    size=11,
                    color=tokens.text_secondary,
                    expand=True,
                    overflow=ft.TextOverflow.ELLIPSIS,
                )
            )
        controls.extend(
            [
                *(
                    [
                        widgets.flat_button(
                            t("编辑") if self._show_preview else t("预览"),
                            self._toggle_preview,
                            tokens,
                            compact=True,
                            active=self._show_preview,
                            disabled=buf.error is not None,
                            tooltip=t("切换 Markdown 预览与编辑"),
                        )
                    ]
                    if _is_markdown(self.path)
                    else []
                ),
                widgets.flat_button(
                    t("注解 {count}", count=len(self.annotations))
                    if self.annotations
                    else t("注解"),
                    self._open_note_editor,
                    tokens,
                    compact=True,
                    disabled=buf.error is not None or self._show_preview,
                    tooltip=t("为选中代码或当前行添加笔记"),
                ),
                widgets.flat_button(
                    "Diff",
                    self._toggle_diff,
                    tokens,
                    compact=True,
                    active=self._show_diff,
                    disabled=buf.error is not None,
                ),
                widgets.flat_button(
                    t("还原"),
                    self._revert,
                    tokens,
                    compact=True,
                    disabled=not buf.dirty,
                ),
                widgets.flat_button(
                    t("保存"),
                    self._save,
                    tokens,
                    compact=True,
                    primary=True,
                    disabled=not buf.dirty,
                ),
                widgets.icon_button(
                    "close",
                    self._close,
                    tokens,
                    tooltip=t("关闭文件"),
                    size=14,
                ),
            ]
        )
        return ft.Row(
            controls=controls,
            spacing=6 if compact else 8,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
            scroll=ft.ScrollMode.AUTO,
        )

    def _close(self) -> None:
        if self.on_close is not None:
            self.on_close(self.path)
        else:
            self.controller.close_file(self.path)

    def _changed(self, event: Any = None) -> None:
        value = self._editor.value
        if value is None and event is not None:
            data = getattr(event, "data", None)
            if isinstance(data, str):
                value = data
        self.buffer.content = value or ""
        if self.on_change is not None:
            self.on_change(self.path, self.buffer.content)
        self.controller.notify()

    def _open_note_editor(self) -> None:
        """Ask the Flutter editor to open its inline note card."""
        if self.buffer.error is not None or self._show_diff or self._show_preview:
            return
        spawn = getattr(self.controller, "spawn", None)
        if callable(spawn):
            spawn(self._editor.open_note())

    def _toggle_preview(self) -> None:
        """Switch a Markdown document between rendered preview and editing."""
        self._show_preview = not self._show_preview
        if self._show_preview:
            self._show_diff = False
        self.sync()
        self.controller.notify()

    def _toggle_diff(self) -> None:
        self._show_diff = not self._show_diff
        self.sync()
        self.controller.notify()

    def _save(self) -> None:
        saved = self.buffer.save()
        if saved and self.on_save is not None:
            self.on_save(self.path, self.buffer.content)
        self.sync()
        self.controller.notify()

    def _revert(self) -> None:
        self.buffer.content = self.buffer.original
        self.buffer.error = None
        self._editor.value = self.buffer.original
        self.sync()
        self.controller.notify()


__all__ = [
    "Annotation",
    "EditorView",
    "FileBuffer",
    "create_project_directory",
    "create_project_file",
    "delete_project_entry",
    "file_tree_controls",
    "load_buffer",
    "project_files",
    "project_images",
    "project_relative",
    "project_root_for",
    "rename_project_entry",
]
