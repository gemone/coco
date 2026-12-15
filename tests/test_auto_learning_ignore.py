"""Auto-learning's working-tree hygiene: the store owns its directory's ignore.

The store keeps its own ``.agents/coco/.gitignore``, so nothing under that
directory shows up as untracked. These tests drive real git against temporary
repositories.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from coco.auto_learning.records import Record
from coco.auto_learning.store import Store

BEGIN = "# >>> coco auto-learning managed >>>"
END = "# <<< coco auto-learning managed <<<"
BLOCK = f"{BEGIN}\n*\n{END}\n".encode()
BLOCK_CRLF = f"{BEGIN}\r\n*\r\n{END}\r\n".encode()
BLOCK_CR = f"{BEGIN}\r*\r{END}\r".encode()


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    result = _git(repo, "init", "-q")
    assert result.returncode == 0, result.stderr
    return repo


def _record(text: str = "use uv") -> Record:
    return Record(source="session", session="s", role="user", text=text, ts=1.0)


def _ignored(repo: Path, path: str) -> bool:
    return _git(repo, "check-ignore", "--quiet", path).returncode == 0


def test_the_store_directory_is_invisible_to_git(tmp_path):
    repo = _init_repo(tmp_path)
    root = repo / ".agents" / "coco"
    store = Store(root)
    store.load()
    store.append([_record()])
    store.save_state(store.state)
    store.write_memory("# learned memory\n")

    status = _git(repo, "status", "--porcelain", "--untracked-files=all")
    assert status.returncode == 0, status.stderr
    assert status.stdout == ""

    for name in (".gitignore", "records.jsonl", "state.json", "memory.md"):
        assert _ignored(repo, f".agents/coco/{name}"), name


def test_user_rules_survive_and_the_managed_block_moves_last(tmp_path):
    repo = _init_repo(tmp_path)
    root = repo / ".agents" / "coco"
    root.mkdir(parents=True)
    gitignore = root / ".gitignore"
    gitignore.write_text(
        "# my rules\n"
        "local-notes.txt\n"
        "\n"
        f"{BEGIN}\n"
        "records.jsonl\n"
        f"{END}\n"
        "\n"
        "*.keep\n",
        encoding="utf-8",
    )

    Store(root).load()
    Store(root).load()
    text = gitignore.read_text(encoding="utf-8")

    assert "local-notes.txt" in text
    assert "*.keep" in text
    assert text.count(BEGIN) == 1
    assert text.count(END) == 1
    assert "records.jsonl" not in text, "the old managed body is dropped"
    assert text.rstrip().endswith(f"{BEGIN}\n*\n{END}")
    assert text.index("*.keep") < text.index(f"{BEGIN}\n*")

    status = _git(repo, "status", "--porcelain", "--untracked-files=all")
    assert status.returncode == 0, status.stderr
    assert status.stdout == ""


def test_repeated_loads_keep_the_gitignore_identical(tmp_path):
    root = tmp_path / ".agents" / "coco"
    Store(root).load()
    first = (root / ".gitignore").read_text(encoding="utf-8")

    Store(root).load()
    second = (root / ".gitignore").read_text(encoding="utf-8")

    assert second == first


def test_an_old_store_directory_gains_full_ignore(tmp_path):
    repo = _init_repo(tmp_path)
    root = repo / ".agents" / "coco"
    root.mkdir(parents=True)
    (root / "records.jsonl").write_text("", encoding="utf-8")
    (root / "state.json").write_text("{}\n", encoding="utf-8")
    (root / ".gitignore").write_text(
        "records.jsonl\nstate.json\n*.tmp\n", encoding="utf-8"
    )

    Store(root).load()

    assert (root / ".gitignore").read_bytes() == BLOCK
    assert _ignored(repo, ".agents/coco/.gitignore")
    status = _git(repo, "status", "--porcelain", "--untracked-files=all")
    assert status.returncode == 0, status.stderr
    assert status.stdout == ""


def test_missing_gitignore_is_created_with_the_managed_block(tmp_path):
    root = tmp_path / ".agents" / "coco"

    Store(root).load()

    assert (root / ".gitignore").read_bytes() == BLOCK


def test_a_concurrent_creation_is_reread_and_merged(tmp_path, monkeypatch):
    root = tmp_path / ".agents" / "coco"
    gitignore = root / ".gitignore"
    original_open = Path.open
    raced = {"done": False}

    def open_(path: Path, mode: str = "r", *args, **kwargs):
        if path == gitignore and mode == "xb" and not raced["done"]:
            raced["done"] = True
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"elsewhere.txt")
            raise FileExistsError(str(path))
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_)
    Store(root).load()
    monkeypatch.undo()

    assert raced["done"]
    assert gitignore.read_bytes() == b"elsewhere.txt\n" + BLOCK


def test_non_utf8_rules_are_preserved_byte_for_byte(tmp_path):
    root = tmp_path / ".agents" / "coco"
    root.mkdir(parents=True)
    gitignore = root / ".gitignore"
    raw = b"# caf\xe9\n\xffnotes.txt\n\xc3\x28\n"
    gitignore.write_bytes(raw)

    Store(root).load()

    assert gitignore.read_bytes() == raw + BLOCK


def test_missing_trailing_newline_gets_one_line_separator(tmp_path):
    root = tmp_path / ".agents" / "coco"
    root.mkdir(parents=True)
    gitignore = root / ".gitignore"
    gitignore.write_bytes(b"local.txt")

    Store(root).load()

    assert gitignore.read_bytes() == b"local.txt\n" + BLOCK


def test_crlf_rules_keep_their_line_endings(tmp_path):
    root = tmp_path / ".agents" / "coco"
    root.mkdir(parents=True)
    gitignore = root / ".gitignore"
    raw = b"# my rules\r\nlocal.txt\r\n"
    gitignore.write_bytes(raw)

    Store(root).load()

    assert gitignore.read_bytes() == raw + BLOCK_CRLF


def test_cr_only_rules_keep_their_line_endings_and_merge_idempotently(tmp_path):
    root = tmp_path / ".agents" / "coco"
    root.mkdir(parents=True)
    gitignore = root / ".gitignore"
    raw = b"# my rules\rlocal.txt\r"
    gitignore.write_bytes(raw)

    Store(root).load()
    first = gitignore.read_bytes()
    Store(root).load()
    second = gitignore.read_bytes()

    assert first == second == raw + BLOCK_CR
    assert b"\n" not in first


def test_isolated_markers_are_kept(tmp_path):
    root = tmp_path / ".agents" / "coco"
    root.mkdir(parents=True)
    gitignore = root / ".gitignore"
    raw = f"mine.txt\n{BEGIN}\n{END}\n".encode()
    gitignore.write_bytes(raw)

    Store(root).load()

    assert gitignore.read_bytes() == raw + BLOCK


def test_unclosed_begin_followed_by_user_rule_is_kept(tmp_path):
    root = tmp_path / ".agents" / "coco"
    root.mkdir(parents=True)
    gitignore = root / ".gitignore"
    raw = f"{BEGIN}\nlocal.txt\n".encode()
    gitignore.write_bytes(raw)

    Store(root).load()

    assert gitignore.read_bytes() == raw + BLOCK


def test_complete_block_followed_by_user_rule_moves_last(tmp_path):
    root = tmp_path / ".agents" / "coco"
    root.mkdir(parents=True)
    gitignore = root / ".gitignore"
    gitignore.write_bytes(f"{BEGIN}\n*\n{END}\n*.keep\n".encode())

    Store(root).load()

    assert gitignore.read_bytes() == f"*.keep\n{BLOCK.decode()}".encode()


def test_multiple_complete_blocks_collapse_to_one(tmp_path):
    root = tmp_path / ".agents" / "coco"
    root.mkdir(parents=True)
    gitignore = root / ".gitignore"
    gitignore.write_bytes(
        f"{BEGIN}\n*\n{END}\nmine.txt\n{BEGIN}\n*\n{END}\n".encode()
    )

    Store(root).load()

    data = gitignore.read_bytes()
    assert data == b"mine.txt\n" + BLOCK
    assert data.count(BEGIN.encode()) == 1
    assert data.count(END.encode()) == 1


def test_legacy_rules_mixed_with_user_rules_only_get_the_block_appended(tmp_path):
    root = tmp_path / ".agents" / "coco"
    root.mkdir(parents=True)
    gitignore = root / ".gitignore"
    raw = b"mine.txt\nrecords.jsonl\nstate.json\n*.tmp\n"
    gitignore.write_bytes(raw)

    Store(root).load()

    assert gitignore.read_bytes() == raw + BLOCK


def test_tracked_memory_stays_tracked_and_other_untracked_stays_ignored(tmp_path):
    repo = _init_repo(tmp_path)
    root = repo / ".agents" / "coco"
    root.mkdir(parents=True)
    (root / "memory.md").write_text("# learned memory\n", encoding="utf-8")
    assert _git(repo, "add", ".agents/coco/memory.md").returncode == 0
    before = _git(repo, "ls-files", "--stage", ".agents/coco/memory.md").stdout
    assert before
    status_before = _git(repo, "status", "--porcelain", "--untracked-files=all")

    store = Store(root)
    store.load()
    store.append([_record()])
    store.save_state(store.state)

    after = _git(repo, "ls-files", "--stage", ".agents/coco/memory.md").stdout
    assert after == before, "the index entry is unchanged"
    assert _ignored(repo, ".agents/coco/records.jsonl")
    status = _git(repo, "status", "--porcelain", "--untracked-files=all")
    assert status.returncode == 0, status.stderr
    assert status.stdout == status_before.stdout
    assert "records.jsonl" not in status.stdout
    assert ".gitignore" not in status.stdout


def test_untracked_files_outside_the_store_still_show(tmp_path):
    repo = _init_repo(tmp_path)
    root = repo / ".agents" / "coco"
    Store(root).load()
    (repo / "other.txt").write_text("x\n", encoding="utf-8")
    (repo / ".agents" / "sibling.txt").write_text("y\n", encoding="utf-8")

    status = _git(repo, "status", "--porcelain", "--untracked-files=all")

    lines = sorted(status.stdout.splitlines())
    assert lines == ["?? .agents/sibling.txt", "?? other.txt"]
