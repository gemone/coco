"""Ignore rules for ``glob`` and ``grep``: hard directories, ``.gitignore``
stacks, deterministic order, and the caps applied after filtering.

These run the tools themselves over a seeded tree. The shared walk is what
the two tools use, so one scenario often checks both: a directory pruned for
``glob`` is pruned for ``grep`` too, and a rule that rescues a file under one
tool does the same under the other.
"""

import os
import threading
from pathlib import Path

import pytest
from coco.tools import builtin, ignore

pytestmark = pytest.mark.anyio


def seed(directory: Path, name: str = "file.txt", text: str = "needle\n") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(text)


def symlink_or_skip(link: Path, target: Path, *, directory: bool = False) -> None:
    """Create a symlink, or skip when the platform cannot."""
    try:
        link.symlink_to(target, target_is_directory=directory)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks are unusable here: {exc}")


class _FakeEntry:
    """Minimal ``os.DirEntry`` stand-in for junction-walk tests."""

    def __init__(
        self,
        name: str,
        *,
        is_file: bool = False,
        is_dir: bool = False,
        is_symlink: bool = False,
        is_junction: bool = False,
    ) -> None:
        self.name = name
        self._is_file = is_file
        self._is_dir = is_dir
        self._is_symlink = is_symlink
        self._is_junction = is_junction

    def is_file(self, *, follow_symlinks: bool = True) -> bool:
        return self._is_file

    def is_dir(self, *, follow_symlinks: bool = True) -> bool:
        return self._is_dir

    def is_symlink(self) -> bool:
        return self._is_symlink

    def is_junction(self) -> bool:
        return self._is_junction


class _FakeScandir:
    """Context manager matching ``os.scandir`` over fixed entries."""

    def __init__(self, entries: list[_FakeEntry]) -> None:
        self._entries = entries

    def __enter__(self):
        return iter(self._entries)

    def __exit__(self, *exc_info: object) -> bool:
        return False


async def test_hard_ignored_directories_do_not_fill_the_caps(tmp_path, monkeypatch):
    """Tool state and build output are pruned before they are read, so a few
    files there cannot consume the glob or grep caps ahead of real source."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtin, "_GLOBS", 2)
    monkeypatch.setattr(builtin, "_FILES", 1)
    monkeypatch.setattr(builtin, "_HITS", 1)
    seed(tmp_path / "src", "app.py")

    for name in (".git", ".venv", "node_modules", "build"):
        directory = tmp_path / name
        directory.mkdir()
        for index in range(3):
            (directory / f"{index}.py").write_text("needle\n")

    assert await builtin.Glob().run({"pattern": "**/*.py"}) == "src/app.py"
    assert await builtin.Grep().run({"pattern": "needle"}) == "src/app.py:1: needle"


async def test_windows_hard_ignored_directories_match_case_insensitively(
    tmp_path, monkeypatch
):
    """Under Windows semantics, ``Build`` and ``.VENV`` are hard ignored."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ignore, "_WINDOWS", True)
    seed(tmp_path / "Build", "drop.py")
    seed(tmp_path / ".VENV", "drop.py")
    seed(tmp_path / "src", "app.py")

    assert await builtin.Glob().run({"pattern": "**/*.py"}) == "src/app.py"
    assert await builtin.Grep().run({"pattern": "needle"}) == "src/app.py:1: needle"


@pytest.mark.skipif(os.name == "nt", reason="POSIX names are case-sensitive")
async def test_posix_hard_ignored_directories_stay_case_sensitive(
    tmp_path, monkeypatch
):
    """With POSIX semantics, only the exact lower-case names are pruned."""
    probe = tmp_path / "CaseProbe"
    probe.write_text("probe", encoding="utf-8")
    if (tmp_path / "caseprobe").exists():
        pytest.skip("requires a case-sensitive filesystem")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ignore, "_WINDOWS", False)
    seed(tmp_path / "Build", "keep.py")
    seed(tmp_path / "build", "drop.py")

    assert await builtin.Glob().run({"pattern": "**/*.py"}) == "Build/keep.py"


def test_directory_junctions_are_not_entered_or_listed(tmp_path, monkeypatch):
    """A junction is skipped like a directory symlink: never entered or listed,
    even if a stat would call it a directory or a file."""
    root = tmp_path / "root"
    root.mkdir()
    entries = [
        _FakeEntry("real.txt", is_file=True),
        _FakeEntry("jdir", is_dir=True, is_file=True, is_junction=True),
        _FakeEntry("ldir", is_dir=True, is_symlink=True),
    ]
    visited: list[Path] = []

    def fake_scandir(path):
        visited.append(Path(path))
        return _FakeScandir(entries if Path(path) == root else [])

    monkeypatch.setattr(ignore.os, "scandir", fake_scandir)
    assert list(ignore.walk_files(root)) == [root / "real.txt"]
    assert visited == [root], "a junction is never entered"


def test_an_explicit_junction_root_is_entered_once(tmp_path, monkeypatch):
    """The walk never inspects the root's own entry type, so a root that is a
    junction is entered once like a symlinked root."""
    root = tmp_path / "junction-root"
    visited: list[Path] = []

    def fake_scandir(path):
        visited.append(Path(path))
        return _FakeScandir([_FakeEntry("top.txt", is_file=True)])

    monkeypatch.setattr(ignore.os, "scandir", fake_scandir)
    assert list(ignore.walk_files(root)) == [root / "top.txt"]
    assert visited == [root]


async def test_a_root_gitignore_ignores_files_and_directories(tmp_path, monkeypatch):
    """A root file rule, its ``!`` rescue, and a directory rule all take
    effect; grep and glob see the same view."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".gitignore").write_text("*.log\n!keep.log\nsecret/\n")
    (tmp_path / "drop.log").write_text("needle\n")
    (tmp_path / "keep.log").write_text("needle\n")
    seed(tmp_path / "secret", "hidden.txt")
    seed(tmp_path / "src", "app.py")

    assert await builtin.Glob().run({"pattern": "**/*.log"}) == "keep.log"

    out = await builtin.Grep().run({"pattern": "needle"})
    assert "keep.log:1: needle" in out
    assert "drop.log" not in out
    assert "secret" not in out
    assert "src/app.py:1: needle" in out


async def test_nested_gitignores_apply_to_their_subtree_and_deeper_rules_win(
    tmp_path, monkeypatch
):
    """A nested rule reaches only its own subtree; a deeper negation beats a
    shallower ignore, and a deeper ignore beats a shallower negation. A name
    ignored in a child does not touch the same name at the root."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".gitignore").write_text("*.tmp\n")
    seed(tmp_path / "sub", ".gitignore", "!keep.tmp\nlocal.txt\n")
    seed(tmp_path / "sub" / "deep", ".gitignore", "keep.tmp\n")
    (tmp_path / "a.tmp").write_text("needle\n")
    (tmp_path / "local.txt").write_text("needle\n")
    (tmp_path / "sub" / "keep.tmp").write_text("needle\n")
    (tmp_path / "sub" / "other.tmp").write_text("needle\n")
    (tmp_path / "sub" / "local.txt").write_text("needle\n")
    (tmp_path / "sub" / "deep" / "keep.tmp").write_text("needle\n")

    assert await builtin.Glob().run({"pattern": "**/*.tmp"}) == "sub/keep.tmp"
    assert await builtin.Glob().run({"pattern": "**/*.txt"}) == "local.txt"

    out = await builtin.Grep().run({"pattern": "needle"})
    assert "sub/keep.tmp:1: needle" in out
    assert "local.txt:1: needle" in out
    for ignored in ("a.tmp", "sub/other.tmp", "sub/local.txt", "sub/deep/keep.tmp"):
        assert ignored not in out


async def test_a_gitignore_negation_cannot_restore_a_hard_ignored_directory(
    tmp_path, monkeypatch
):
    """Hard ignores are checked before any rule, and a literal pattern that
    names the directory does not list inside it either."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".gitignore").write_text(
        "!node_modules/keep.py\n!build/keep.py\n!.venv/keep.py\n"
    )
    for name in (".venv", "node_modules", "build"):
        seed(tmp_path / name, "keep.py")
    seed(tmp_path / "src", "app.py")

    assert await builtin.Glob().run({"pattern": "**/*.py"}) == "src/app.py"
    assert await builtin.Glob().run({"pattern": ".venv/**/*.py"}) == "(no matches)"
    assert await builtin.Grep().run({"pattern": "needle"}) == "src/app.py:1: needle"


async def test_an_explicit_path_bypasses_ignore_rules(tmp_path, monkeypatch):
    """An ignored file named directly is searched and read; the rules govern
    tree walks, not a path the caller chose."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".gitignore").write_text("secret.txt\n")
    (tmp_path / "secret.txt").write_text("needle\n")
    seed(tmp_path / ".venv", "hidden.py")

    assert await builtin.Grep().run({"pattern": "needle", "path": "secret.txt"}) == (
        "secret.txt:1: needle"
    )
    assert await builtin.Grep().run({"pattern": "needle", "path": ".venv/hidden.py"}) == (
        ".venv/hidden.py:1: needle"
    )
    assert (await builtin.ReadFile().run({"path": "secret.txt"})).startswith("needle\n")
    assert (await builtin.ReadFile().run({"path": ".venv/hidden.py"})).startswith(
        "needle\n"
    )


async def test_a_grep_path_directory_is_a_new_root(tmp_path, monkeypatch):
    """A directory path starts a fresh rule stack: the parent's rules do not
    reach in, while the directory's own rules and hard ignores below it do."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".gitignore").write_text("*.txt\nsub/\n")
    seed(tmp_path, "root.txt")
    seed(tmp_path / "sub", ".gitignore", "hidden.txt\n")
    (tmp_path / "sub" / "visible.txt").write_text("needle\n")
    (tmp_path / "sub" / "hidden.txt").write_text("needle\n")
    seed(tmp_path / "sub" / ".venv", "drop.py")

    assert await builtin.Grep().run({"pattern": "needle", "path": "sub"}) == (
        "sub/visible.txt:1: needle"
    )


async def test_rules_above_the_search_root_are_not_read(tmp_path, monkeypatch):
    """The walk starts its stack at the root; a parent's ``.gitignore`` is
    somebody else's tree."""
    (tmp_path / ".gitignore").write_text("*.txt\n")
    root = tmp_path / "project"
    seed(root, "a.txt")
    monkeypatch.chdir(root)

    assert await builtin.Glob().run({"pattern": "**/*.txt"}) == "a.txt"
    assert await builtin.Grep().run({"pattern": "needle"}) == "a.txt:1: needle"


async def test_directory_symlinks_are_not_followed_and_file_symlinks_stay_readable(
    tmp_path, monkeypatch
):
    """A directory link is never entered -- a cycle or an escape stays out --
    while a link to a file is still a searchable file."""
    monkeypatch.chdir(tmp_path)
    seed(tmp_path / "target", "inner.txt")
    symlink_or_skip(tmp_path / "linkdir", tmp_path / "target", directory=True)
    (tmp_path / "real.txt").write_text("needle\n")
    symlink_or_skip(tmp_path / "link.txt", tmp_path / "real.txt")

    globbed = await builtin.Glob().run({"pattern": "**/*.txt"})
    assert "target/inner.txt" in globbed.splitlines()
    assert "link.txt" in globbed.splitlines()
    assert "linkdir" not in globbed

    out = await builtin.Grep().run({"pattern": "needle"})
    assert "target/inner.txt:1: needle" in out
    assert "link.txt:1: needle" in out
    assert "linkdir" not in out


async def test_glob_filters_before_the_cap_and_sorts(tmp_path, monkeypatch):
    """The cap counts listed files, not raw matches: an ignored earlier name
    cannot push a real one out, and the surviving names stay sorted."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtin, "_GLOBS", 2)
    (tmp_path / ".gitignore").write_text("a-ignored.txt\n")
    for name in ("a-ignored.txt", "b.txt", "c.txt", "d.txt"):
        (tmp_path / name).write_text("needle\n")

    assert await builtin.Glob().run({"pattern": "**/*.txt"}) == (
        "b.txt\nc.txt\n(stopped at 2 entries)"
    )


async def test_a_bad_gitignore_line_is_skipped_not_fatal(tmp_path, monkeypatch):
    """A lone ``!`` or backslash would reject the whole file; the other lines
    still apply."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".gitignore").write_text("!\n\\\nignored.txt\n")
    (tmp_path / "ignored.txt").write_text("needle\n")
    (tmp_path / "kept.txt").write_text("needle\n")

    assert await builtin.Glob().run({"pattern": "**/*.txt"}) == "kept.txt"
    assert await builtin.Grep().run({"pattern": "needle"}) == "kept.txt:1: needle"


async def test_gitignore_anchors_comments_and_escapes(tmp_path, monkeypatch):
    """A leading slash anchors a rule to the root, a hash is a comment unless
    escaped, and an escaped bang is a literal name rather than a negation."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".gitignore").write_text(
        "# drop-me.txt\n/anchored.txt\n\\#hash.txt\n\\!bang.txt\n"
    )
    seed(tmp_path, "drop-me.txt")
    seed(tmp_path, "anchored.txt")
    seed(tmp_path, "#hash.txt")
    seed(tmp_path, "!bang.txt")
    seed(tmp_path / "sub", "anchored.txt")

    expected = "drop-me.txt\nsub/anchored.txt"
    assert await builtin.Glob().run({"pattern": "**/*.txt"}) == expected
    assert await builtin.Grep().run({"pattern": "needle"}) == (
        "drop-me.txt:1: needle\nsub/anchored.txt:1: needle"
    )


async def test_walk_order_matches_sorted_paths_for_glob_and_grep(tmp_path, monkeypatch):
    """The lazy heap walk yields in sorted path-segment order, matching the
    previous sorted-tree view for both tools."""
    monkeypatch.chdir(tmp_path)
    for name in ("a/z.txt", "a/inner.txt", "a-b/x.txt", "a.txt", "b.txt"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("needle\n")
    relative = sorted(
        path.relative_to(tmp_path) for path in tmp_path.rglob("*") if path.is_file()
    )
    ordered = [path.as_posix() for path in relative]
    assert ordered == ["a/inner.txt", "a/z.txt", "a-b/x.txt", "a.txt", "b.txt"]

    assert await builtin.Glob().run({"pattern": "**/*.txt"}) == "\n".join(ordered)
    assert await builtin.Grep().run({"pattern": "needle"}) == "\n".join(
        f"{name}:1: needle" for name in ordered
    )


async def test_glob_stops_lazily_at_the_cap(tmp_path, monkeypatch):
    """Glob pulls entries from the walk until the cap (plus the one lookahead
    that proves truncation) and never materializes the rest of the tree."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtin, "_GLOBS", 3)
    seen = 0

    def walk(root: Path):
        nonlocal seen
        for index in range(10_000):
            seen += 1
            yield root / f"{index:05d}.txt"

    monkeypatch.setattr(builtin, "walk_files", walk)
    out = await builtin.Glob().run({"pattern": "**/*.txt"})
    assert out == "00000.txt\n00001.txt\n00002.txt\n(stopped at 3 entries)"
    assert seen == 4


async def test_grep_file_cap_counts_only_after_ignore_filtering(tmp_path, monkeypatch):
    """Ignored files do not consume the filtered-file cap."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtin, "_FILES", 3)
    (tmp_path / ".gitignore").write_text("0-*.txt\n")
    for index in range(5):
        (tmp_path / f"0-ignored-{index}.txt").write_text("needle\n")
    for name in ("a.txt", "b.txt", "c.txt"):
        (tmp_path / name).write_text("needle\n")

    out = await builtin.Grep().run({"pattern": "needle"})
    assert out == "a.txt:1: needle\nb.txt:1: needle"


async def test_grep_stops_reading_after_the_hit_cap(tmp_path, monkeypatch):
    """Once the hit cap is reached, no later file is read."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtin, "_HITS", 1)
    for name in ("a.txt", "b.txt", "c.txt"):
        (tmp_path / name).write_text("needle\nneedle\n")
    reads: list[str] = []
    original = Path.read_bytes

    def read(self: Path) -> bytes:
        reads.append(self.name)
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", read)
    out = await builtin.Grep().run({"pattern": "needle"})
    assert out == "a.txt:1: needle\n(stopped at 1 hits)"
    assert reads == ["a.txt"]


async def test_grep_hit_cap_at_a_file_boundary_reports_truncation(
    tmp_path, monkeypatch
):
    """When the cap is filled exactly at the last match of a file, the next
    file is still probed: a later match means the result is truncated."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtin, "_HITS", 1)
    (tmp_path / "a.txt").write_text("alpha one\n")
    (tmp_path / "b.txt").write_text("alpha two\n")

    out = await builtin.Grep().run({"pattern": "alpha"})
    assert out == "a.txt:1: alpha one\n(stopped at 1 hits)"


async def test_grep_hit_cap_at_a_file_boundary_without_a_later_match_is_whole(
    tmp_path, monkeypatch
):
    """The boundary probe finds nothing further: the result stays complete."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtin, "_HITS", 1)
    (tmp_path / "a.txt").write_text("alpha one\n")
    (tmp_path / "b.txt").write_text("beta two\n")

    assert await builtin.Grep().run({"pattern": "alpha"}) == "a.txt:1: alpha one"


async def test_grep_single_file_scan_stops_reading_at_the_next_hit(
    tmp_path, monkeypatch
):
    """A single file is scanned no further than the line that proves a hit was
    cut off: reaching the budget alone does not stop the scan."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtin, "_HITS", 2)
    (tmp_path / "f.txt").write_text("x\nx\nx\nx\n")
    calls = 0

    class CountingPattern:
        def search(self, line: str) -> bool:
            nonlocal calls
            calls += 1
            return True

    monkeypatch.setattr(builtin.re, "compile", lambda pattern: CountingPattern())
    out = await builtin.Grep().run({"pattern": "x"})
    assert calls == 3
    assert out == "f.txt:1: x\nf.txt:2: x\n(stopped at 2 hits)"


async def test_grep_single_file_hit_budget_without_a_further_match_is_not_truncated(
    tmp_path, monkeypatch
):
    """Hitting the budget at the last match of a file, with plain lines after
    it, is a complete result -- no truncation note."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtin, "_HITS", 1)
    (tmp_path / "f.txt").write_text("needle\nplain\nmore plain\n")

    assert await builtin.Grep().run({"pattern": "needle"}) == "f.txt:1: needle"


async def test_grep_single_file_budget_reports_truncation_only_with_a_next_match(
    tmp_path, monkeypatch
):
    """After the budget is reached, the rest of the file is searched: a plain
    stretch is not truncation, a later match is."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtin, "_HITS", 2)
    (tmp_path / "f.txt").write_text("x\nx\nplain\nplain\nx\n")

    assert await builtin.Grep().run({"pattern": "x"}) == (
        "f.txt:1: x\nf.txt:2: x\n(stopped at 2 hits)"
    )


async def test_grep_exactly_the_default_cap_is_not_reported_as_truncated(
    tmp_path, monkeypatch
):
    """A file with exactly 200 hits and nothing matching after them is whole."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("needle\n" * 200 + "plain\n")

    out = await builtin.Grep().run({"pattern": "needle"})
    assert "(stopped" not in out
    assert len(out.splitlines()) == 200


async def test_an_explicit_symlink_directory_root_is_searched_once(tmp_path, monkeypatch):
    """A directory given as ``path`` is trusted even when it is a symlink: it
    is entered once as the root, its own rules apply, ancestor rules do not,
    and symlinks below it are not followed."""
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "real"
    seed(target, "top.txt")
    (target / "hidden.txt").write_text("needle\n")
    (target / ".gitignore").write_text("hidden.txt\n")
    seed(target / "nested", "deep.txt")
    symlink_or_skip(target / "nested" / "loop", target, directory=True)
    (tmp_path / ".gitignore").write_text("*.txt\n")
    symlink_or_skip(tmp_path / "linkdir", target, directory=True)

    out = await builtin.Grep().run({"pattern": "needle", "path": "linkdir"})
    assert out == (
        "linkdir/nested/deep.txt:1: needle\nlinkdir/top.txt:1: needle"
    )


async def test_read_file_listing_uses_the_shared_ignore_walk(tmp_path, monkeypatch):
    """``read_file(path=<dir>, glob=...)`` sees the same tree as glob and
    grep: hard-ignored directories are pruned and the root's .gitignore
    applies. A directory named directly is a new root, so its own top-level
    files are listed even when the name is hard-ignored."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".gitignore").write_text("ignored.py\n")
    for name in ("keep.py", "ignored.py"):
        (tmp_path / name).write_text("needle\n")
    for name in (".git", ".venv", "node_modules"):
        seed(tmp_path / name, "drop.py")
    seed(tmp_path / "src", "app.py")

    assert await builtin.ReadFile().run({"path": ".", "glob": "**/*.py"}) == (
        "keep.py\nsrc/app.py"
    )
    assert await builtin.ReadFile().run({"path": ".venv", "glob": "**/*.py"}) == (
        ".venv/drop.py"
    )


async def test_read_file_listing_counts_the_cap_after_filtering(tmp_path, monkeypatch):
    """The 200-entry cap counts listed files: an ignored earlier name cannot
    push a real one out, and the truncation note appears only past the cap."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtin, "_GLOBS", 2)
    (tmp_path / ".gitignore").write_text("a-ignored.py\n")
    for name in ("a-ignored.py", "b.py", "c.py", "d.py"):
        (tmp_path / name).write_text("")

    assert await builtin.ReadFile().run({"path": ".", "glob": "**/*.py"}) == (
        "b.py\nc.py\n(stopped at 2 entries)"
    )


async def test_grep_include_narrows_candidates_to_matching_paths(tmp_path, monkeypatch):
    """``include`` keeps only files whose path relative to the search root
    matches the glob, so one extension can be searched alone."""
    monkeypatch.chdir(tmp_path)
    seed(tmp_path / "src", "app.py")
    seed(tmp_path / "src", "notes.txt")
    seed(tmp_path / "docs", "readme.md")

    assert await builtin.Grep().run({"pattern": "needle", "include": "**/*.py"}) == (
        "src/app.py:1: needle"
    )


async def test_grep_exclude_skips_a_directory(tmp_path, monkeypatch):
    """``exclude`` drops matching paths, including a whole directory."""
    monkeypatch.chdir(tmp_path)
    seed(tmp_path / "vendor", "lib.txt")
    seed(tmp_path / "src", "app.txt")

    assert await builtin.Grep().run({"pattern": "needle", "exclude": "vendor/**"}) == (
        "src/app.txt:1: needle"
    )
    # A bare directory form is rejected instead of silently filtering
    # nothing; the recursive form is how the files under one are named.
    with pytest.raises(ValueError, match="selects directories only"):
        await builtin.Grep().run({"pattern": "needle", "exclude": "vendor/"})


async def test_grep_include_and_exclude_combine(tmp_path, monkeypatch):
    """``include`` chooses the candidate set and ``exclude`` then removes
    from it: both must hold for a file to be searched."""
    monkeypatch.chdir(tmp_path)
    for name in ("keep.py", "drop.py", "other.txt"):
        seed(tmp_path, name)

    assert await builtin.Grep().run(
        {"pattern": "needle", "include": "**/*.py", "exclude": "drop.py"}
    ) == "keep.py:1: needle"


async def test_grep_filters_before_the_file_cap(tmp_path, monkeypatch):
    """The file cap counts surviving candidates: filtered files earlier in
    the walk cannot consume the budget and hide a real match."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtin, "_FILES", 2)
    for name in ("a.txt", "b.txt", "c.txt"):
        seed(tmp_path, name)
    seed(tmp_path, "real.py")

    assert await builtin.Grep().run({"pattern": "needle", "include": "**/*.py"}) == (
        "real.py:1: needle"
    )


async def test_grep_globs_apply_to_a_single_file_path(tmp_path, monkeypatch):
    """A file ``path`` is matched by its basename relative to its parent, so
    include can keep it and exclude can drop it."""
    monkeypatch.chdir(tmp_path)
    seed(tmp_path, "notes.txt")

    assert await builtin.Grep().run(
        {"pattern": "needle", "path": "notes.txt", "include": "*.txt"}
    ) == "notes.txt:1: needle"
    assert await builtin.Grep().run(
        {"pattern": "needle", "path": "notes.txt", "exclude": "*.txt"}
    ) == "(no matches)"


async def test_grep_rejects_non_string_glob_filters(tmp_path, monkeypatch):
    """A filter that is not a string fails loudly instead of filtering
    nothing."""
    monkeypatch.chdir(tmp_path)
    seed(tmp_path, "a.txt")

    with pytest.raises(ValueError, match="include must be a glob string"):
        await builtin.Grep().run({"pattern": "needle", "include": ["*.py"]})
    with pytest.raises(ValueError, match="exclude must be a glob string"):
        await builtin.Grep().run({"pattern": "needle", "exclude": 3})


@pytest.mark.parametrize(
    ("pattern", "error", "message"),
    [
        ("", ValueError, "Unacceptable pattern"),
        ("/abs/*.py", NotImplementedError, "Non-relative patterns"),
        ("vendor/", ValueError, "selects directories only"),
    ],
)
async def test_glob_and_listing_reject_patterns_that_cannot_match_a_file(
    tmp_path, monkeypatch, pattern, error, message
):
    """The same invalid globs fail the same way for ``glob`` and a
    ``read_file`` listing instead of answering ``(no matches)``."""
    monkeypatch.chdir(tmp_path)
    seed(tmp_path, "a.txt")

    with pytest.raises(error, match=message):
        await builtin.Glob().run({"pattern": pattern})
    with pytest.raises(error, match=message):
        await builtin.ReadFile().run({"path": ".", "glob": pattern})


async def test_grep_filters_reject_patterns_that_cannot_match_a_file(
    tmp_path, monkeypatch
):
    """``include`` and ``exclude`` use the glob validation: an empty,
    absolute or directory-only pattern is an error, not an empty search."""
    monkeypatch.chdir(tmp_path)
    seed(tmp_path, "a.txt")

    for name in ("include", "exclude"):
        with pytest.raises(ValueError, match=f"Unacceptable {name}: ''"):
            await builtin.Grep().run({"pattern": "needle", name: ""})
        with pytest.raises(NotImplementedError, match="Non-relative patterns"):
            await builtin.Grep().run({"pattern": "needle", name: "/abs/*.py"})
        with pytest.raises(ValueError, match="selects directories only"):
            await builtin.Grep().run({"pattern": "needle", name: "vendor/"})


async def test_glob_and_listing_agree_item_by_item(tmp_path, monkeypatch):
    """``glob`` and ``read_file(glob=...)`` share one scan: same order, same
    cap note, same empty answer, for the working tree and a named subtree."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtin, "_GLOBS", 2)
    for name in ("a.py", "b.py", "c.py", "d.py"):
        seed(tmp_path, name)
    seed(tmp_path / "src", "nested.py")

    expected = "a.py\nb.py\n(stopped at 2 entries)"
    assert await builtin.Glob().run({"pattern": "**/*.py"}) == expected
    assert await builtin.ReadFile().run({"path": ".", "glob": "**/*.py"}) == expected

    nested = "src/nested.py"
    assert await builtin.Glob().run({"pattern": "src/*.py"}) == nested
    assert await builtin.ReadFile().run({"path": "src", "glob": "*.py"}) == nested

    assert await builtin.Glob().run({"pattern": "**/*.md"}) == "(no matches)"
    assert await builtin.ReadFile().run({"path": ".", "glob": "**/*.md"}) == (
        "(no matches)"
    )


async def test_grep_without_filters_skips_per_candidate_filter_paths(
    tmp_path, monkeypatch
):
    """With neither ``include`` nor ``exclude`` the unfiltered fast path runs:
    no candidate has a relative filter path built for it."""
    monkeypatch.chdir(tmp_path)
    seed(tmp_path, "a.txt")

    def fail(*args, **kwargs):
        raise AssertionError("a filter path was built without a filter")

    monkeypatch.setattr(builtin, "PurePosixPath", fail)

    assert await builtin.Grep().run({"pattern": "needle"}) == "a.txt:1: needle"


async def test_grep_stats_its_path_off_the_event_loop(tmp_path, monkeypatch):
    """``path`` is classified with a stat on a worker thread, so a slow
    filesystem cannot block the event loop."""
    monkeypatch.chdir(tmp_path)
    seed(tmp_path, "a.txt")
    target = tmp_path / "a.txt"
    event_loop_thread = threading.current_thread()
    main_thread_calls: list[bool] = []
    original = Path.is_file

    def record(self: Path) -> bool:
        if self == target:
            main_thread_calls.append(threading.current_thread() is event_loop_thread)
        return original(self)

    monkeypatch.setattr(Path, "is_file", record)

    assert await builtin.Grep().run({"pattern": "needle", "path": "a.txt"}) == (
        "a.txt:1: needle"
    )
    assert main_thread_calls == [False]
