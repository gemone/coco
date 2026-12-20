"""The desktop's local project registry.

Projects are normalized working directories with a stable key and display
name.  The registry is persisted in the ``gui`` section of the state file via
the shared preference helpers; the current working directory is always the
first registered project and a corrupted preference list falls back to it.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

from coco.api.assembly import ProjectRef
from coco.agent.uiconfig import read_gui_preferences, write_gui_preferences


@dataclass(frozen=True, slots=True)
class ProjectEntry:
    key: str
    root: Path
    name: str
    profile: str = ""

    def to_ref(self, *, profile: str | None = None) -> ProjectRef:
        return ProjectRef(
            key=self.key,
            root=self.root,
            name=self.name,
            profile=profile if profile is not None else self.profile,
        )

    def display_path(self) -> str:
        """A compact ``~``-relative path when the root is under home."""
        home = Path.home()
        try:
            relative = self.root.relative_to(home)
        except ValueError:
            return str(self.root)
        return "~" if not relative.parts else f"~/{relative.as_posix()}"


def normalize_root(path: Path | str) -> Path:
    return Path(path).expanduser().resolve()


def entry_for(path: Path | str, *, name: str = "", profile: str = "") -> ProjectEntry:
    root = normalize_root(path)
    label = name.strip() or root.name or str(root)
    return ProjectEntry(key=str(root), root=root, name=label, profile=profile)


class ProjectRegistry:
    """Registered projects, ordered with the initial project first."""

    def __init__(self, projects: list[ProjectEntry] | None = None) -> None:
        self._projects: list[ProjectEntry] = []
        self._seen: set[str] = set()
        for item in projects or []:
            self._append(item)

    def _append(self, item: ProjectEntry) -> bool:
        key = str(item.root)
        if key in self._seen:
            return False
        self._seen.add(key)
        self._projects.append(
            ProjectEntry(key=key, root=item.root, name=item.name or item.root.name, profile=item.profile)
        )
        return True

    @classmethod
    def load(
        cls,
        *,
        initial_root: Path | str | None = None,
        profile: str = "",
        path: Path | None = None,
    ) -> ProjectRegistry:
        """Load persisted projects, then put ``initial_root`` (cwd) first."""
        raw: Any = read_gui_preferences().get("projects", ())
        entries: list[ProjectEntry] = []
        if isinstance(raw, list):
            for item in raw:
                if not isinstance(item, dict):
                    continue
                root = item.get("root")
                if not isinstance(root, str) or not root:
                    continue
                try:
                    entries.append(
                        entry_for(
                            root,
                            name=str(item.get("name", "")),
                            profile=str(item.get("profile", "")),
                        )
                    )
                except (OSError, ValueError):
                    continue
        root = initial_root if initial_root is not None else Path.cwd()
        try:
            first = entry_for(root, profile=profile)
        except (OSError, ValueError):
            first = None
        ordered: list[ProjectEntry] = []
        if first is not None:
            ordered.append(first)
        ordered.extend(entries)
        return cls(ordered)

    @property
    def projects(self) -> tuple[ProjectEntry, ...]:
        return tuple(self._projects)

    def first(self) -> ProjectEntry:
        if not self._projects:
            return entry_for(Path.cwd())
        return self._projects[0]

    def get(self, key: str) -> ProjectEntry | None:
        for item in self._projects:
            if item.key == key:
                return item
        return None

    def add(
        self,
        path: Path | str,
        *,
        name: str = "",
        profile: str = "",
        save: bool = True,
    ) -> ProjectEntry:
        """Register a directory; an existing entry is returned unchanged."""
        root = normalize_root(path)
        existing = self.get(str(root))
        if existing is not None:
            return existing
        if not root.exists() or not root.is_dir():
            raise ValueError(f"project path is not a directory: {root}")
        item = entry_for(root, name=name, profile=profile)
        self._append(item)
        if save:
            self.persist()
        return item

    def persist(self) -> None:
        prefs = read_gui_preferences()
        prefs["projects"] = [
            {
                "root": str(item.root),
                "name": item.name,
                **({"profile": item.profile} if item.profile else {}),
            }
            for item in self._projects
        ]
        write_gui_preferences(prefs)


def existing_directory(text: str) -> Path | None:
    """Resolve a typed path to an existing directory, or None."""
    candidate = text.strip().strip("\"'")
    if not candidate:
        return None
    try:
        path = Path(os.path.expandvars(candidate)).expanduser().resolve()
    except (OSError, ValueError):
        return None
    return path if path.is_dir() else None


__all__ = [
    "ProjectEntry",
    "ProjectRegistry",
    "entry_for",
    "existing_directory",
    "normalize_root",
]
