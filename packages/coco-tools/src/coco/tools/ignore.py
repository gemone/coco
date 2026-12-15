"""Ignore rules for the built-in tree search tools.

``glob`` and ``grep`` share one walk so the two cannot drift apart on what is
searchable.  A directory named for a tool's own state (``.git``, ``.venv``,
``node_modules``, a build output) is pruned before it is entered: nothing
under it is read, its own ``.gitignore`` is not consulted, and a ``!`` rule
cannot bring it back.  Every other directory contributes the rules of its
``.gitignore`` to the subtree below it, and the rules are interpreted relative
to the directory that holds them.  The search root's own rules are the first
ones; ancestors above the root are never read.

The walk is lazy and deterministic: a heap of directory entries is ordered by
path segments, so the yielded paths come out in the same order as the sorted
tree, yet only the directories needed to reach the next file are read.  A
root that is a symlink to a directory is trusted and entered once as the
search root; directory symlinks below it are never followed, so a cycle
cannot recurse.  A symlink to a file remains a searchable file.  On Windows
the hard-ignored directory names are matched case-insensitively, and a
directory junction/reparse point (``DirEntry.is_junction()``) is treated like
a directory symlink: never entered or listed; an explicit root that is a
junction is still entered once as the root.

A bad line in a ``.gitignore`` is skipped, not fatal: the rest of the file
still applies.
"""

import heapq
import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from pathspec import GitIgnoreSpec

#: Directory names pruned at any depth, before the walker enters them.  These
#: are tool state and generated output: searching them is never what a tree
#: search means, and one of them can hold enough files to fill a result cap.
HARD_IGNORED_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".tox",
        ".nox",
        "dist",
        "build",
    }
)

_IGNORE_FILE = ".gitignore"

#: Whether Windows filesystem semantics apply: case-insensitive hard ignores
#: and directory junctions treated as directory links. Kept module-level so
#: tests can exercise both branches on one platform.
_WINDOWS = os.name == "nt"

_HARD_IGNORED_DIRS_FOLDED = frozenset(name.casefold() for name in HARD_IGNORED_DIRS)

#: One heap item: the path's segments from the root, whether it is a directory
#: (1) or a file (0), its path, and the rule stack governing its directory.
#: Distinct entries never share a segment tuple, so the later fields are never
#: compared.
_Item = tuple[tuple[str, ...], int, Path, tuple["_Rule", ...]]


@dataclass(frozen=True)
class _Rule:
    """One directory's ``.gitignore``, matched against paths below it."""

    base: Path
    spec: GitIgnoreSpec


def walk_files(root: Path) -> Iterator[Path]:
    """Every non-ignored file under ``root``, in deterministic path order.

    ``root`` is the search root: its ``.gitignore`` applies, but a
    ``.gitignore`` above it does not.  A root that is a symlink to a directory
    is entered once as the root; symlinks below it are not followed.  A
    missing or unreadable root answers no files rather than raising -- grep
    treats a path that is not a file as an empty tree.
    """
    heap: list[_Item] = []
    _push_children(heap, root, (), _load_rules(root))
    while heap:
        parts, is_dir, path, rules = heapq.heappop(heap)
        if is_dir:
            _push_children(heap, path, parts, (*rules, *_load_rules(path)))
        else:
            yield path


def _hard_ignored(name: str) -> bool:
    """Whether a directory name is hard-ignored; case-insensitive on Windows."""
    if _WINDOWS:
        return name.casefold() in _HARD_IGNORED_DIRS_FOLDED
    return name in HARD_IGNORED_DIRS


def _is_junction(entry: object) -> bool:
    """Whether ``entry`` is a directory junction, when the platform reports it.

    ``os.DirEntry.is_junction`` exists on Python 3.12+; entries without it are
    never junctions.
    """
    is_junction = getattr(entry, "is_junction", None)
    return bool(is_junction()) if callable(is_junction) else False


def _push_children(
    heap: list[_Item],
    directory: Path,
    parts: tuple[str, ...],
    rules: tuple[_Rule, ...],
) -> None:
    """Read one directory's entries and push the searchable ones on the heap."""
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                path = directory / entry.name
                child_parts = (*parts, entry.name)
                try:
                    if _is_junction(entry):
                        # A junction is a directory link: never entered and
                        # never listed as a file.
                        continue
                    if entry.is_symlink():
                        # A symlink to a file is a file; a symlink to a
                        # directory is never entered, and a broken link is
                        # neither.
                        if entry.is_file() and not _ignored(path, False, rules):
                            heapq.heappush(heap, (child_parts, 0, path, rules))
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        if _hard_ignored(entry.name) or _ignored(path, True, rules):
                            continue
                        heapq.heappush(heap, (child_parts, 1, path, rules))
                        continue
                    if entry.is_file(follow_symlinks=False) and not _ignored(path, False, rules):
                        heapq.heappush(heap, (child_parts, 0, path, rules))
                except OSError:
                    # A file or directory that vanished or cannot be statted
                    # mid-walk is not an error for a search: the rest of the
                    # tree still counts.
                    continue
    except OSError:
        return


def _load_rules(directory: Path) -> tuple[_Rule, ...]:
    """The rules one directory contributes, or none when it has no readable
    ``.gitignore``."""
    path = directory / _IGNORE_FILE
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ()
    spec = _spec(text.splitlines())
    return (_Rule(directory, spec),) if spec is not None else ()


def _spec(lines: list[str]) -> GitIgnoreSpec | None:
    """A compiled spec, retrying line by line when one bad line -- a lone
    ``!`` or backslash, say -- would otherwise reject the whole file."""
    try:
        return GitIgnoreSpec.from_lines(lines)
    except ValueError:
        pass
    kept: list[str] = []
    for line in lines:
        try:
            GitIgnoreSpec.from_lines([line])
        except ValueError:
            continue
        kept.append(line)
    return GitIgnoreSpec.from_lines(kept) if kept else None


def _ignored(path: Path, is_dir: bool, rules: Sequence[_Rule]) -> bool:
    """Whether ``path`` is ignored by the rule stack, deepest file first.

    A directory is matched with a trailing slash so directory-only patterns
    (``build/``) and file patterns that also match directories behave as in
    Git.  A rule from a deeper ``.gitignore`` wins over every shallower one,
    including a ``!`` negation.
    """
    for rule in reversed(rules):
        try:
            relative = path.relative_to(rule.base).as_posix()
        except ValueError:
            continue
        if is_dir:
            relative += "/"
        check = rule.spec.check_file(relative)
        if check.include is not None:
            return bool(check.include)
    return False
