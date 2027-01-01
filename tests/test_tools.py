"""The built-in coding tools: caps, clipping, and the registration chain.

Caps are module constants, so each cap test monkeypatches the constant and
pins the behavior it produces. The closing test pins the whole chain -- the
``tools`` entry point lands in the agent profile, sets up through the
extension point, and the aggregation yields the wire names.

The write semantics -- the per-path lock, the digest an overwrite is checked
against, the diff every result carries -- run as scripted scenarios on the
tools alone: a seed file, a round of calls, the content and the result texts
checked against what was asked for. No model, no loop.
"""

import hashlib
import os
import shlex
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import anyio
import pytest
from coco.api.config import AppConfig
from coco.api.errors import ConfigError
from coco.api.hooks import CommandVerdict
from coco.api.models import Session
from coco.api.provider import ModelSpec
from coco.api.tools import Tool
from coco.core.config import load
from coco.core.plan import plan_for
from coco.tools import builtin

from conftest import assembly, plan_of, real_ctx

pytestmark = pytest.mark.anyio

SESSION = Session(id="session")
SPEC = ModelSpec(id="scripted")


def symlink_or_skip(link: Path, target: Path, *, directory: bool = False) -> None:
    """Create a symlink, or skip when the platform cannot."""
    try:
        link.symlink_to(target, target_is_directory=directory)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks are unusable here: {exc}")


def footer(text: str) -> str:
    """The digest footer a full read of ``text`` ends with."""
    digest = hashlib.sha256(text.encode()).hexdigest()[:16]
    return f"(sha256:{digest}, {len(text.splitlines())} lines, {len(text.encode())} bytes)"


def native(text: str) -> str:
    """Text as a newly created file lands here: platform line endings."""
    return text.replace("\n", os.linesep)


def flat(text: str) -> str:
    """Command output with platform line endings folded for comparison."""
    return text.replace("\r\n", "\n")


def digest_of(result: str) -> str:
    """The ``sha256:…`` value on a read result's footer line."""
    line = next(line for line in result.splitlines() if line.startswith("(sha256:"))
    return line[1:].split(",", 1)[0]


async def one_round(*calls: tuple[Tool, dict]) -> list[str]:
    """Run the calls as one tool round -- task-group children, the way the
    loop's execution phase runs them -- and answer the results in landing
    order."""
    results: list[str] = []

    async def land(tool: Tool, arguments: dict) -> None:
        results.append(await tool.run(arguments))

    async with anyio.create_task_group() as tg:
        for tool, arguments in calls:
            tg.start_soon(land, tool, arguments)
    return results


async def test_read_file_returns_the_file_text_with_its_digest(tmp_path, monkeypatch):
    """A full read ends with the digest footer -- sha256 prefix, line count,
    byte count of the whole file -- the value write_file demands before an
    overwrite. The digest is sha256 over the UTF-8 text, at 16 hex digits."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("alpha\nbeta\n")
    assert await builtin.ReadFile().run({"path": "notes.txt"}) == (
        f"alpha\nbeta\n(sha256:e49c81e2d2f84e25, 2 lines, 11 bytes)"
    )


async def test_a_full_read_footer_names_the_sha256_of_the_file_bytes(tmp_path, monkeypatch):
    """The protocol's token: the footer's digest is sha256 over the file's
    UTF-8 bytes, truncated to 16 hex digits -- the only value write_file
    accepts back."""
    monkeypatch.chdir(tmp_path)
    text = "alpha\nbeta\n"
    (tmp_path / "f.txt").write_text(text)
    out = await builtin.ReadFile().run({"path": "f.txt"})
    expected = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    assert out.splitlines()[-1] == f"(sha256:{expected}, 2 lines, 11 bytes)"


async def test_read_file_clips_at_the_line_cap_and_appends_the_note(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtin, "_READ_LINES", 3)
    (tmp_path / "big.txt").write_text("1\n2\n3\n4\n5\n")
    out = await builtin.ReadFile().run({"path": "big.txt"})
    assert out.startswith("1\n2\n3\n")
    assert out.endswith(
        "… (clipped at 3 lines / 262144 bytes)\n" + footer("1\n2\n3\n4\n5\n")
    ), "the footer describes the whole file, not the clipped view"


async def test_a_missing_read_raises_oserror(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(OSError):
        await builtin.ReadFile().run({"path": "nope.txt"})


async def test_an_empty_read_is_the_footer_alone(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "empty.txt").write_text("")
    assert await builtin.ReadFile().run({"path": "empty.txt"}) == footer("")


async def test_write_file_creates_parents_and_reports_lines_and_bytes(tmp_path, monkeypatch):
    """A created file's result is its head line and the digest footer: the
    content is the call's own argument, so there is no diff to show."""
    monkeypatch.chdir(tmp_path)
    out = await builtin.WriteFile().run({"path": "deep/dir/file.txt", "content": "héllo\nworld\n"})
    landed = native("héllo\nworld\n")
    assert out == f"created deep/dir/file.txt (2 lines, {len(landed.encode())} bytes)\n{footer(landed)}"
    assert (tmp_path / "deep" / "dir" / "file.txt").read_text() == "héllo\nworld\n"


async def test_write_file_says_when_it_overwrote_an_existing_file(tmp_path, monkeypatch):
    """The rail's one line tells created from overwritten: a write that
    replaces a file is the case a reader most wants named. The overwrite
    carries the digest of the read it was composed from, and the result
    shows what it changed: the diff, then the digest of what landed."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("old\n")
    read = await builtin.ReadFile().run({"path": "f.txt"})
    out = await builtin.WriteFile().run(
        {"path": "f.txt", "content": "new\n", "expected_digest": digest_of(read)}
    )
    assert out == (
        "overwrote f.txt (1 lines, 4 bytes)\n"
        "--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n-old\n+new\n"
        f"{footer('new\n')}"
    )
    assert (tmp_path / "f.txt").read_text() == "new\n"


async def test_overwriting_an_existing_file_without_a_digest_is_refused(tmp_path, monkeypatch):
    """A whole-file write the model never read before would revert whatever
    the file holds: the refusal names the digest it needs and where to find
    it, and the file stands. A new file needs no digest."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("old\n")
    with pytest.raises(ValueError, match=r"overwriting f.txt needs expected_digest.*read_file it first"):
        await builtin.WriteFile().run({"path": "f.txt", "content": "new\n"})
    assert (tmp_path / "f.txt").read_text() == "old\n"
    assert await builtin.WriteFile().run({"path": "new.txt", "content": "x"}) == (
        f"created new.txt (1 lines, 1 bytes)\n{footer('x')}"
    )


async def test_a_stale_overwrite_is_refused_without_naming_a_digest(tmp_path, monkeypatch):
    """The conflict scenario from the write-semantics evaluation: the model
    reads config.py, another writer changes it, the model writes the whole
    file from its stale read. The refusal names no digest -- a value may only
    come from a successful read -- so the model re-reads; that read hands
    back the current one and the retry lands, its diff showing the foreign
    change kept and the model's own made."""
    monkeypatch.chdir(tmp_path)
    seed = '"""Runtime configuration."""\n\nDEBUG = True\n'
    foreign = seed + "LOG_LEVEL = \"warning\"\n"
    fresh = foreign.replace("DEBUG = True", "DEBUG = False")
    (tmp_path / "config.py").write_text(seed)
    stale = digest_of(await builtin.ReadFile().run({"path": "config.py"}))
    (tmp_path / "config.py").write_text(foreign)

    with pytest.raises(ValueError) as raised:
        await builtin.WriteFile().run(
            {"path": "config.py", "content": fresh, "expected_digest": stale}
        )

    assert str(raised.value) == (
        "config.py changed since your read; read_file config.py again, then "
        "retry with the sha256 value from its last line"
    )
    assert hashlib.sha256(foreign.encode()).hexdigest()[:16] not in str(raised.value)
    assert (tmp_path / "config.py").read_text() == foreign

    current = digest_of(await builtin.ReadFile().run({"path": "config.py"}))
    out = await builtin.WriteFile().run(
        {"path": "config.py", "content": fresh, "expected_digest": current}
    )
    assert out == (
        f"overwrote config.py (4 lines, {len(fresh.encode())} bytes)\n"
        "--- a/config.py\n+++ b/config.py\n@@ -2,3 +2,3 @@\n \n-DEBUG = True\n"
        f"+DEBUG = False\n LOG_LEVEL = \"warning\"\n{footer(fresh)}"
    )
    assert (tmp_path / "config.py").read_text() == fresh


async def test_a_vanished_target_is_created_without_a_digest(tmp_path, monkeypatch):
    """Read, then the file disappears before the write: the overwrite
    degrades to create semantics -- no digest is demanded and the write
    lands."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("old\n")
    assert "sha256:" in await builtin.ReadFile().run({"path": "f.txt"})
    (tmp_path / "f.txt").unlink()

    out = await builtin.WriteFile().run({"path": "f.txt", "content": "new\n"})

    landed = native("new\n")
    assert out == f"created f.txt (1 lines, {len(landed.encode())} bytes)\n{footer(landed)}"
    assert (tmp_path / "f.txt").read_text() == "new\n"


async def test_write_refusals_never_name_the_actual_digest(tmp_path, monkeypatch):
    """The digest is a read token, not a hint: a refusal that printed the
    target's actual value would let a model overwrite without ever reading
    the file. Both refusals -- missing and stale -- keep it to themselves."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("old\n")
    actual = hashlib.sha256(b"old\n").hexdigest()[:16]
    with pytest.raises(ValueError) as missing:
        await builtin.WriteFile().run({"path": "f.txt", "content": "new\n"})
    assert actual not in str(missing.value)

    stale = digest_of(await builtin.ReadFile().run({"path": "f.txt"}))
    (tmp_path / "f.txt").write_text("foreign\n")
    current = hashlib.sha256(b"foreign\n").hexdigest()[:16]
    with pytest.raises(ValueError) as refused:
        await builtin.WriteFile().run(
            {"path": "f.txt", "content": "new\n", "expected_digest": stale}
        )
    assert current not in str(refused.value)
    assert "sha256:" + current not in str(refused.value)
    assert (tmp_path / "f.txt").read_text() == "foreign\n"


@pytest.mark.parametrize("form", ["bare", "upper", "full"])
async def test_the_expected_digest_is_accepted_in_its_printed_and_bare_forms(
    tmp_path, monkeypatch, form
):
    """The read prints ``sha256:…``; a model that drops the prefix, uppercases
    it or hands back the full hash is still naming the same digest."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("old\n")
    full = hashlib.sha256(b"old\n").hexdigest()
    handed = {"bare": full[:16], "upper": full[:16].upper(), "full": f"sha256:{full}"}[form]
    out = await builtin.WriteFile().run(
        {"path": "f.txt", "content": "new\n", "expected_digest": handed}
    )
    assert out.startswith("overwrote f.txt (1 lines, 4 bytes)\n")


@pytest.mark.parametrize("bad", ["abc", "sha256:", "zzzzzzzzzzzzzzzz", 7, True])
async def test_a_malformed_expected_digest_is_named(tmp_path, monkeypatch, bad):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("old\n")
    with pytest.raises(ValueError, match="is not a sha256 digest"):
        await builtin.WriteFile().run({"path": "f.txt", "content": "new\n", "expected_digest": bad})
    assert (tmp_path / "f.txt").read_text() == "old\n"


async def test_write_file_counts_an_empty_file_as_no_lines(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = await builtin.WriteFile().run({"path": "empty.txt", "content": ""})
    assert out == f"created empty.txt (0 lines, 0 bytes)\n{footer('')}"
    assert (tmp_path / "empty.txt").read_text() == ""


async def test_edit_file_replaces_the_one_match(tmp_path, monkeypatch):
    """The result is the head line, a one-context unified diff of the change
    and the digest footer of what landed: the proof in the model's own
    frame, where the old shape only described the arguments."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("alpha beta")
    out = await builtin.EditFile().run(
        {"path": "f.txt", "old_string": "beta", "new_string": "BETA"}
    )
    assert out == (
        "edited f.txt (1 -> 1 lines)\n"
        "--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n-alpha beta\n+alpha BETA\n"
        f"{footer('alpha BETA')}"
    )
    assert (tmp_path / "f.txt").read_text() == "alpha BETA"


async def test_edit_file_reports_a_multi_line_replacement(tmp_path, monkeypatch):
    """The line delta is what the rail's one line can say about the change;
    the diff shows it."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("one\ntwo\n")
    out = await builtin.EditFile().run(
        {"path": "f.txt", "old_string": "one\ntwo", "new_string": "one\ntwo\nthree"}
    )
    assert out == (
        "edited f.txt (2 -> 3 lines)\n"
        "--- a/f.txt\n+++ b/f.txt\n@@ -2 +2,2 @@\n two\n+three\n"
        f"{footer('one\ntwo\nthree\n')}"
    )
    assert (tmp_path / "f.txt").read_text() == "one\ntwo\nthree\n"


async def test_an_edit_footer_hashes_the_final_disk_bytes(tmp_path, monkeypatch):
    """An edit's footer describes what landed, not what the model argued:
    its digest is sha256 over the stored bytes, truncated to 16 hex digits,
    so the next overwrite can be checked against it."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("alpha\nbeta\n")

    out = await builtin.EditFile().run(
        {"path": "f.txt", "old_string": "beta", "new_string": "gamma"}
    )

    landed = (tmp_path / "f.txt").read_text()
    expected = hashlib.sha256(landed.encode("utf-8")).hexdigest()[:16]
    assert landed == "alpha\ngamma\n"
    assert out.splitlines()[-1] == (
        f"(sha256:{expected}, 2 lines, {len(landed.encode('utf-8'))} bytes)"
    )


async def test_an_edit_shows_each_hunk_with_one_line_of_context(tmp_path, monkeypatch):
    """Two hunks far apart come back as two hunks, each with one line of
    context on either side and nothing between them."""
    monkeypatch.chdir(tmp_path)
    lines = [f"line {no}" for no in range(1, 11)]
    (tmp_path / "f.txt").write_text("\n".join(lines) + "\n")
    edited = [f"LINE {no}" if no in (2, 9) else f"line {no}" for no in range(1, 11)]

    out = await builtin.EditFile().run(
        {"path": "f.txt", "old_string": "\n".join(lines), "new_string": "\n".join(edited)}
    )

    assert out == (
        "edited f.txt (10 -> 10 lines)\n"
        "--- a/f.txt\n+++ b/f.txt\n"
        "@@ -1,3 +1,3 @@\n line 1\n-line 2\n+LINE 2\n line 3\n"
        "@@ -8,3 +8,3 @@\n line 8\n-line 9\n+LINE 9\n line 10\n"
        f"{footer(chr(10).join(edited) + chr(10))}"
    )


async def test_a_long_diff_folds_into_a_count(tmp_path, monkeypatch):
    """The diff is capped: a change touching forty lines shows the first
    thirty diff lines and a count of the rest."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("\n".join(f"old {no}" for no in range(40)) + "\n")
    out = await builtin.EditFile().run(
        {"path": "f.txt", "old_string": "old", "new_string": "NEW", "replace_all": True}
    )
    lines = out.split("\n")
    assert lines[0] == "edited f.txt (40 replaced; 1 -> 1 lines)"
    assert lines[1 : 1 + builtin._DIFF_LINES] == [
        "--- a/f.txt",
        "+++ b/f.txt",
        "@@ -1,40 +1,40 @@",
        *[f"-old {no}" for no in range(27)],
    ]
    assert lines[1 + builtin._DIFF_LINES] == f"… ({83 - builtin._DIFF_LINES} more)"
    assert lines[-1] == footer("\n".join(f"NEW {no}" for no in range(40)) + "\n")


async def test_edit_file_without_a_match_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("alpha")
    with pytest.raises(ValueError, match="not found"):
        await builtin.EditFile().run(
            {"path": "f.txt", "old_string": "beta", "new_string": "x"}
        )


async def test_edit_and_write_file_refuse_an_oversized_file_before_reading(
    tmp_path, monkeypatch
):
    """edit_file and write_file materialize the whole existing file, so they
    refuse files over _FILE_BYTES up front — the same guard read_file
    applies — and leave the bytes untouched."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtin, "_FILE_BYTES", 8)
    (tmp_path / "huge.txt").write_text("0123456789\n")
    before = (tmp_path / "huge.txt").read_bytes()
    for tool, arguments in (
        (builtin.EditFile(), {"path": "huge.txt", "old_string": "0", "new_string": "x"}),
        (builtin.WriteFile(), {"path": "huge.txt", "content": "x"}),
    ):
        with pytest.raises(ValueError, match="over the 8-byte limit"):
            await tool.run(dict(arguments))
    assert (tmp_path / "huge.txt").read_bytes() == before


async def test_edit_file_with_ambiguous_matches_raises_naming_the_count(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("x x")
    with pytest.raises(ValueError, match="matches 2 times"):
        await builtin.EditFile().run(
            {"path": "f.txt", "old_string": "x", "new_string": "y"}
        )


async def test_edit_file_edits_lands_every_entry_in_one_result(tmp_path, monkeypatch):
    """An ``edits`` call applies every entry against the file as read and
    answers one head line, a diff with every hunk and a single digest footer."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.py").write_text("def a():\n    return 1\n\n\ndef b():\n    return 2\n")
    out = await builtin.EditFile().run(
        {
            "path": "f.py",
            "edits": [
                {"old_string": "def a():", "new_string": "def alpha():"},
                {"old_string": "return 2", "new_string": "return 20"},
            ],
        }
    )
    final = "def alpha():\n    return 1\n\n\ndef b():\n    return 20\n"
    assert (tmp_path / "f.py").read_text() == final
    lines = out.splitlines()
    assert lines[0] == "edited f.py (2 -> 2 lines)"
    assert sum(line.startswith("@@") for line in lines) == 2
    assert sum(line.startswith("(sha256:") for line in lines) == 1
    assert "-def a():" in lines and "+def alpha():" in lines
    assert "-    return 2" in lines and "+    return 20" in lines
    assert lines[-1] == footer(final)


async def test_edit_file_edits_is_all_or_nothing_when_a_later_entry_misses(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    source = "alpha\nreturn 1\n"
    (tmp_path / "f.py").write_text(source)
    with pytest.raises(ValueError, match=r"edits\[1\].*not found"):
        await builtin.EditFile().run(
            {
                "path": "f.py",
                "edits": [
                    {"old_string": "alpha", "new_string": "beta"},
                    {"old_string": "return 2", "new_string": "return 3"},
                ],
            }
        )
    assert (tmp_path / "f.py").read_bytes() == source.encode()


async def test_edit_file_edits_refuses_overlapping_matches(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = "    return 1\n"
    (tmp_path / "f.py").write_text(source)
    with pytest.raises(ValueError, match=r"edits\[1\].*overlaps edits\[0\]"):
        await builtin.EditFile().run(
            {
                "path": "f.py",
                "edits": [
                    {"old_string": "return 1\n", "new_string": "return 2\n"},
                    {"old_string": "    return 1", "new_string": "    return 3"},
                ],
            }
        )
    assert (tmp_path / "f.py").read_bytes() == source.encode()


async def test_edit_file_edits_entry_honors_replace_all(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("x y x\n")
    out = await builtin.EditFile().run(
        {
            "path": "f.txt",
            "edits": [
                {"old_string": "x", "new_string": "z", "replace_all": True},
                {"old_string": "y", "new_string": "w"},
            ],
        }
    )
    assert (tmp_path / "f.txt").read_text() == "z w z\n"
    assert out.endswith(footer("z w z\n"))


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (
            {
                "old_string": "a",
                "new_string": "b",
                "edits": [{"old_string": "a", "new_string": "c"}],
            },
            "edit_file takes either edits",
        ),
        (
            {"replace_all": True, "edits": [{"old_string": "a", "new_string": "b"}]},
            "cannot combine edits with top-level replace_all",
        ),
    ],
)
async def test_edit_file_edits_conflicts_with_the_single_edit_arguments(
    tmp_path, monkeypatch, arguments, message
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("a\n")
    with pytest.raises(ValueError, match=message):
        await builtin.EditFile().run({"path": "f.txt", **arguments})
    assert (tmp_path / "f.txt").read_text() == "a\n"


@pytest.mark.parametrize(
    "edits",
    [
        [],
        [{"old_string": "", "new_string": "x"}],
        ["not an object"],
        [{"old_string": "a"}],
        [{"old_string": "a", "new_string": "b", "replace_all": "yes"}],
    ],
)
async def test_edit_file_refuses_malformed_edits_entries(tmp_path, monkeypatch, edits):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("a\n")
    with pytest.raises(ValueError, match=r"edits|empty"):
        await builtin.EditFile().run({"path": "f.txt", "edits": edits})
    assert (tmp_path / "f.txt").read_text() == "a\n"


async def test_run_command_reports_the_exit_and_stdout(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = await builtin.RunCommand().run({"command": "echo coco-tools"})
    assert flat(out) == f"exit 0 (in {tmp_path.resolve().as_posix()})\nstdout:\ncoco-tools\n"


async def test_run_command_reads_stdin_as_eof(tmp_path, monkeypatch):
    # The child gets the null device on stdin, never the agent's own: a
    # command that reads stdin sees EOF at once instead of blocking on the
    # operator's prompt channel (Ref #225).
    monkeypatch.chdir(tmp_path)
    out = await builtin.RunCommand().run(
        {"command": "read -r line; echo \"got[$line]\"", "timeout": 5}
    )
    assert "timed out" not in out
    assert flat(out) == f"exit 0 (in {tmp_path.resolve().as_posix()})\nstdout:\ngot[]\n"


async def test_run_command_reports_a_nonzero_exit_as_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert await builtin.RunCommand().run({"command": "false"}) == f"exit 1 (in {tmp_path.resolve().as_posix()})"


async def test_run_command_times_out_and_returns_the_note(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = await builtin.RunCommand().run(
        {"command": "echo partial-out; sleep 5", "timeout": 0.2}
    )
    assert "partial-out" in out
    assert (
        "(timed out after 0.2s; partial output above; "
        "re-run with background=true for longer work)"
    ) in out


@pytest.mark.parametrize("bad", [0, -1, "abc", True])
async def test_run_command_rejects_an_invalid_timeout(tmp_path, monkeypatch, bad):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="positive number of seconds"):
        await builtin.RunCommand().run({"command": "true", "timeout": bad})


async def test_run_command_clamps_a_foreground_timeout_over_the_cap(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = await builtin.RunCommand().run({"command": "true", "timeout": 300})
    assert out.startswith("(timeout capped at 180s of the requested 300s")
    assert "exit 0" in out


async def test_run_command_reads_milliseconds_as_seconds(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = await builtin.RunCommand(timeout_cap=2).run(
        {"command": "sleep 1", "timeout": 300000}
    )
    assert out.startswith("(timeout capped at 2s of the requested 300s")
    assert "exit 0" in out, "300000 ms reads as 300 s, which still fits after the cap"


async def test_run_command_honours_a_configured_timeout_cap(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = await builtin.RunCommand(timeout_cap=1).run({"command": "true", "timeout": 2})
    assert out.startswith("(timeout capped at 1s of the requested 2s")
    assert "exit 0" in out


@pytest.mark.posix_only
async def test_a_background_command_ignores_the_foreground_cap(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = await builtin.RunCommand().run(
        {"command": "sleep 30", "timeout": 300, "background": True}
    )
    assert out.startswith("task ")
    assert out.endswith(f": running (in {tmp_path.resolve().as_posix()})")
    task_id = out.split()[1]

    stopped = await builtin.Task().run({"action": "stop", "id": task_id})
    assert stopped == f"task {task_id}: stopped (exit -15)"


async def test_coding_tools_reads_the_timeout_cap_from_its_config_section():
    """``CodingTools.setup`` reads ``timeout_cap`` from the plugin's own
    config section; the ``run_command`` it contributes then enforces it."""
    config = AppConfig(plugin_config={"CodingTools": {"timeout_cap": 5}})
    plan = plan_of(builtin.CodingTools, config=config)

    async with assembly(plan, config=config) as (ctx, asm):
        await asm.setup_all()
        tools = [tool for contributed in ctx.hook.tools(session=SESSION, spec=SPEC) for tool in contributed]
        command = next(tool for tool in tools if tool.name == "run_command")
        out = await command.run({"command": "true", "timeout": 6})
        assert out.startswith("(timeout capped at 5s of the requested 6s")


async def test_run_command_shows_stderr_only_when_present(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = await builtin.RunCommand().run({"command": "echo err 1>&2; false"})
    assert flat(out) == f"exit 1 (in {tmp_path.resolve().as_posix()})\nstderr:\nerr\n"


def track_output_sinks(monkeypatch: pytest.MonkeyPatch) -> list[builtin._OutputSink]:
    """Record the bounded sinks ``run_command`` drains its streams into."""
    seen: list[builtin._OutputSink] = []
    original = builtin._OutputSink

    class Tracked(original):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            seen.append(self)

    monkeypatch.setattr(builtin, "_OutputSink", Tracked)
    return seen


def test_the_output_sink_keeps_a_bounded_prefix_and_marks_dropped_bytes():
    """The sink keeps at most the byte cap, records the drop, and still has
    enough bytes to decode the full character prefix."""
    sink = builtin._OutputSink()
    sink.extend("😀".encode() * 30_001)

    assert len(sink.buffer) == builtin._OUTPUT_BYTE_LIMIT
    assert sink.clipped is True
    text = bytes(sink.buffer).decode("utf-8")
    assert len(text) == builtin._OUTPUT_LIMIT
    assert builtin._head(text, clipped=sink.clipped) == (
        "😀" * builtin._OUTPUT_LIMIT + "…(clipped)"
    )


def test_the_output_sink_caps_a_stream_split_across_chunks():
    sink = builtin._OutputSink(limit=7)
    for chunk in (b"abc", b"def", b"ghij", b"kl"):
        sink.extend(chunk)

    assert bytes(sink.buffer) == b"abcdefg"
    assert sink.clipped is True


async def test_run_command_clips_huge_streams_and_bounds_the_drains(tmp_path, monkeypatch):
    """Far more than the cap on both streams returns the same head-clipped
    text while the drain buffers stay at the cap."""
    monkeypatch.chdir(tmp_path)
    seen = track_output_sinks(monkeypatch)

    out = await builtin.RunCommand().run(
        {
            "command": (
                "yes x | tr -d '\\r\\n' | head -c 400000; "
                "yes y | tr -d '\\r\\n' | head -c 400000 >&2"
            )
        }
    )

    assert flat(out) == (
        f"exit 0 (in {tmp_path.resolve().as_posix()})\n"
        "stdout:\n" + "x" * 30000 + "…(clipped)\n"
        "stderr:\n" + "y" * 30000 + "…(clipped)"
    )
    assert len(seen) == 2
    assert all(len(sink.buffer) <= builtin._OUTPUT_BYTE_LIMIT for sink in seen)
    assert all(sink.clipped for sink in seen)


async def test_run_command_keeps_the_bounded_prefix_on_timeout(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seen = track_output_sinks(monkeypatch)

    out = await builtin.RunCommand().run(
        {
            "command": "yes x | tr -d '\\r\\n' | head -c 400000; sleep 30",
            "timeout": 1.0,
        }
    )

    assert "stdout:\n" + "x" * 30000 + "…(clipped)" in flat(out)
    assert "(timed out after 1s;" in out
    assert all(len(sink.buffer) <= builtin._OUTPUT_BYTE_LIMIT for sink in seen)


async def test_run_command_refuses_a_cwd_that_is_no_directory(tmp_path, monkeypatch):
    """``cwd`` has to be an existing directory: a missing path and a
    file are refused before any shell starts, the refusal naming the path."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "file.txt").write_text("x")

    with pytest.raises(ValueError, match="cwd 'nope' does not exist or is not a directory"):
        await builtin.RunCommand().run({"command": "pwd", "cwd": "nope"})
    with pytest.raises(ValueError, match=r"cwd 'file\.txt' does not exist or is not a directory"):
        await builtin.RunCommand().run({"command": "pwd", "cwd": "file.txt"})


async def test_run_command_refuses_a_cwd_outside_the_tree_and_the_temp_dir(
    tmp_path, monkeypatch
):
    """The declared directory is inside the working tree or the platform
    temp directory, nothing else: ``/`` is neither, and the refusal names
    both scopes. A symlink inside the tree resolves to its target and is
    refused the same way."""
    monkeypatch.chdir(tmp_path)
    temp = Path(tempfile.gettempdir()).resolve()

    with pytest.raises(ValueError) as raised:
        await builtin.RunCommand().run({"command": "pwd", "cwd": "/"})
    assert str(raised.value) == (
        f"cwd '/' is outside the working tree {tmp_path.resolve().as_posix()} "
        f"and the temp directory {temp.as_posix()}"
    )
    symlink_or_skip(tmp_path / "escape", Path("/"), directory=True)
    with pytest.raises(ValueError, match="outside the working tree"):
        await builtin.RunCommand().run({"command": "pwd", "cwd": "escape"})


@pytest.mark.posix_only
async def test_run_command_accepts_a_nested_directory_and_the_temp_dir(tmp_path, monkeypatch):
    """A directory nested in the working tree and the temp directory itself
    are both in scope: the command runs there and the result says so."""
    monkeypatch.chdir(tmp_path)
    nested = tmp_path / "nested" / "deeper"
    nested.mkdir(parents=True)

    out = await builtin.RunCommand().run({"command": "pwd", "cwd": "nested/deeper"})
    assert out == f"exit 0 (in {nested.resolve().as_posix()})\nstdout:\n{nested.resolve().as_posix()}\n"

    elsewhere = Path(tempfile.mkdtemp(prefix="coco-work-path-")).resolve()
    try:
        out = await builtin.RunCommand().run({"command": "pwd", "cwd": str(elsewhere)})
    finally:
        elsewhere.rmdir()
    assert out == f"exit 0 (in {elsewhere})\nstdout:\n{elsewhere}\n"


@pytest.mark.posix_only
async def test_run_command_runs_in_the_declared_cwd(tmp_path, monkeypatch):
    """The subprocess's cwd is the resolved ``cwd``: a relative write
    lands there -- not in the working tree -- and the result names the
    directory. A background task runs there too."""
    monkeypatch.chdir(tmp_path)
    work = tmp_path / "docs"
    work.mkdir()

    out = await builtin.RunCommand().run({"command": "touch marker.txt", "cwd": "docs"})
    assert out == f"exit 0 (in {work.resolve().as_posix()})"
    assert (work / "marker.txt").exists()
    assert not (tmp_path / "marker.txt").exists()

    out = await builtin.RunCommand().run(
        {"command": "pwd > where.txt", "cwd": "docs", "background": True}
    )
    task_id = out.split()[1]
    assert out.endswith(f": running (in {work.resolve().as_posix()})")
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not (work / "where.txt").exists():
        await anyio.sleep(0.02)
    assert (work / "where.txt").read_text().strip() == str(work.resolve())
    await builtin.Task().run({"action": "stop", "id": task_id})


def test_run_command_declares_the_prior_names_as_aliases_outside_the_schema():
    """The aliases are declared on the tool and kept out of the schema: the
    loop reads the declaration and maps the call, so the model is never
    asked to learn a second name -- it already sends one of these."""
    tool = builtin.RunCommand()

    assert tool.aliases == {"work_path": "cwd", "workdir": "cwd", "pwd": "cwd"}
    assert "work_path" not in tool.parameters["properties"]
    assert "workdir" not in tool.parameters["properties"]
    assert "pwd" not in tool.parameters["properties"]
    assert "work_path, workdir and pwd are accepted as aliases" in (
        tool.parameters["properties"]["cwd"]["description"]
    )


@pytest.mark.posix_only
async def test_run_path_expands_the_home_tilde(tmp_path, monkeypatch):
    """``~`` expands: with ``HOME`` inside the tree, ``cwd="~"`` runs
    in it; with ``HOME`` outside both scopes it is refused like any other
    path."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(home))

    out = await builtin.RunCommand().run({"command": "pwd", "cwd": "~"})
    assert out == f"exit 0 (in {home.resolve().as_posix()})\nstdout:\n{home.resolve().as_posix()}\n"

    monkeypatch.setenv("HOME", "/")
    with pytest.raises(ValueError, match="outside the working tree"):
        await builtin.RunCommand().run({"command": "pwd", "cwd": "~"})


async def test_a_served_read_runs_in_the_declared_cwd(tmp_path, monkeypatch):
    """A read the policy serves under a declared ``cwd`` reads the
    file under that directory -- the file tools resolve against the working
    tree, so the served path is moved. A listing's glob is rooted at the
    tree and cannot be: the shell runs it in the declared directory."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "notes.txt").write_text("under docs\n")
    (tmp_path / "notes.txt").write_text("at the root\n")
    docs = (tmp_path / "docs").resolve()
    tool = builtin.RunCommand(
        servants={"read_file": builtin.ReadFile(), "glob": builtin.Glob()},
        policy=builtin._command_policy,
    )

    out = await tool.run({"command": "cat notes.txt", "cwd": "docs"})
    assert out == f"[served by read_file] (in {docs.as_posix()})\nunder docs\n{footer('under docs\n')}"

    out = await tool.run({"command": "ls", "cwd": "docs"})
    assert flat(out) == f"exit 0 (in {docs.as_posix()})\nstdout:\nnotes.txt\n"


@pytest.mark.posix_only
async def test_run_command_refuses_a_cd_segment_and_runs_a_bare_pwd(tmp_path, monkeypatch):
    """A ``cd`` inside the command is refused with ``cwd`` named -- the
    directory is declared, never moved inside the line -- while a bare
    ``pwd`` runs and prints the directory it ran in."""
    monkeypatch.chdir(tmp_path)
    tool = builtin.RunCommand(policy=builtin._command_policy)

    with pytest.raises(ValueError, match="run_command runs in cwd — set it instead of cd"):
        await tool.run({"command": "cd /tmp && ls"})
    out = await tool.run({"command": "pwd"})
    assert out == f"exit 0 (in {tmp_path.resolve().as_posix()})\nstdout:\n{tmp_path.resolve().as_posix()}\n"


async def test_glob_lists_files_relative_to_the_working_tree(tmp_path, monkeypatch):
    """``**`` matches zero or more directories on this pathlib, so ``a.txt``
    is listed alongside ``sub/b.txt``."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.txt").write_text("")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("")
    tool = builtin.Glob()

    assert await tool.run({"pattern": "*.txt"}) == "a.txt"
    assert await tool.run({"pattern": "**/*.txt"}) == "a.txt\nsub/b.txt"


async def test_glob_stops_at_the_cap_with_a_note(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtin, "_GLOBS", 1)
    (tmp_path / "a.txt").write_text("")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("")
    out = await builtin.Glob().run({"pattern": "**/*.txt"})
    assert out == "a.txt\n(stopped at 1 entries)"


async def test_glob_without_matches_says_so(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.txt").write_text("")
    assert await builtin.Glob().run({"pattern": "*.md"}) == "(no matches)"


async def test_grep_reports_hits_in_the_file_line_text_format(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("alpha one\nbeta two\nalpha three\n")
    out = await builtin.Grep().run({"pattern": "alpha"})
    assert out == "notes.txt:1: alpha one\nnotes.txt:3: alpha three"


async def test_file_lines_split_on_lf_only_so_form_feeds_do_not_shift_numbers(
    tmp_path, monkeypatch
):
    """A form feed is text, not a line break: ``read_file``'s offset and
    ``grep``'s line numbers must agree with ``sed -n``/``awk`` (LF-only),
    not ``str.splitlines()``, which breaks on ``\x0c`` too (Ref #218)."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "t.py").write_bytes(b"a\n\x0c\nb\n")

    # The middle of the two split halves used to answer with ''.
    assert await builtin.ReadFile().run({"path": "t.py", "offset": 3, "limit": 1}) == "b"

    out = await builtin.Grep().run({"pattern": "^b$"})
    assert out == "t.py:3: b"


async def test_grep_stops_at_the_hit_cap(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtin, "_HITS", 2)
    (tmp_path / "notes.txt").write_text(
        "alpha one\nalpha two\nalpha three\nalpha four\n"
    )
    out = await builtin.Grep().run({"pattern": "alpha"})
    assert out == (
        "notes.txt:1: alpha one\nnotes.txt:2: alpha two\n(stopped at 2 hits)"
    )


async def test_grep_without_matches_says_so(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("alpha one\n")
    assert await builtin.Grep().run({"pattern": "zebra"}) == "(no matches)"


async def test_grep_skips_oversized_files_and_notes_them(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtin, "_FILE_BYTES", 8)
    (tmp_path / "big.txt").write_text("alpha\nalpha\nalpha\n")
    (tmp_path / "small.txt").write_text("alpha\n")
    out = await builtin.Grep().run({"pattern": "alpha"})
    assert out == "small.txt:1: alpha\n(skipped 1 oversized file)"


async def test_the_agent_profile_aggregates_its_tools_through_the_hook(coco_home):
    """Entry point -> hookimpl -> aggregation: the ``tools`` and ``web-fetch``
    plugins ride the agent profile, their hookimpls register during setup, and
    the aggregated hook call yields the wire names."""
    plan = plan_for(load(), profile="agent")

    async with assembly(plan) as (ctx, asm):
        await asm.setup_all()
        names = sorted(t.name for ts in ctx.hook.tools(session=SESSION, spec=SPEC) for t in ts)

    assert names == [
        "browser",
        "edit_file",
        "glob",
        "grep",
        "read_document",
        "read_file",
        "run_command",
        "shell_help",
        "skill",
        "task",
        "web_fetch",
        "web_search",
        "write_file",
    ]


@pytest.mark.posix_only
async def test_a_timed_out_command_takes_its_children_with_it(tmp_path, monkeypatch):
    """The timeout kills the command's process group, not just the shell:
    a pipeline's members must not survive as orphans."""
    import os

    import anyio

    monkeypatch.chdir(tmp_path)
    pidfile = tmp_path / "child.pid"
    out = await builtin.RunCommand().run(
        {
            "command": f"sh -c 'sleep 30 & echo $! > {pidfile}; wait'",
            "timeout": 0.5,
        }
    )

    assert "timed out" in out
    await anyio.sleep(0.1)
    pid = int(pidfile.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@pytest.mark.posix_only
async def test_a_timed_out_command_gets_a_graceful_sigterm_window(tmp_path, monkeypatch):
    """A timeout sends SIGTERM to the group first, so a child's handler runs
    and its exit code is the graceful one, not SIGKILL's -9."""
    monkeypatch.chdir(tmp_path)
    marker = tmp_path / "handled.txt"
    script = (
        "import signal, sys, time\n"
        "def stop(signum, frame):\n"
        f"    open({str(marker)!r}, 'w').write('handled')\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "print('ready', flush=True)\n"
        "time.sleep(30)\n"
    )
    out = await builtin.RunCommand().run(
        {"command": f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}", "timeout": 0.5}
    )

    assert "timed out" in out
    assert out.startswith("exit 0 ")
    assert marker.read_text() == "handled"


@pytest.mark.posix_only
async def test_a_sigterm_ignoring_child_is_force_killed_after_the_grace(tmp_path, monkeypatch):
    """A child that ignores SIGTERM still gets SIGKILL once the grace window
    ends, and the timeout does not wait past that bound."""
    monkeypatch.chdir(tmp_path)
    script = (
        "import signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "print('ready', flush=True)\n"
        "time.sleep(30)\n"
    )
    started = time.monotonic()
    out = await builtin.RunCommand().run(
        {"command": f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}", "timeout": 0.5}
    )

    assert "timed out" in out
    assert out.startswith("exit -9 ")
    assert time.monotonic() - started < 5.0


@pytest.mark.posix_only
async def test_a_timed_out_command_does_not_stall_the_event_loop(tmp_path, monkeypatch):
    """A child that traps SIGTERM holds the timeout in its grace window; the
    loop keeps ticking while the kill waits that window out."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtin, "_KILL_GRACE", 0.6)
    script = (
        "import signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "print('ready', flush=True)\n"
        "time.sleep(30)\n"
    )
    stalls: list[float] = []

    async def ticker() -> None:
        last = time.monotonic()
        while True:
            await anyio.sleep(0.02)
            now = time.monotonic()
            stalls.append(now - last)
            last = now

    out = ""
    async with anyio.create_task_group() as tg:
        tg.start_soon(ticker)
        try:
            out = await builtin.RunCommand().run(
                {"command": f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}", "timeout": 0.2}
            )
        finally:
            tg.cancel_scope.cancel()

    assert "timed out" in out
    assert out.startswith("exit -9 ")
    assert max(stalls) < 0.3, f"event loop stalled: {max(stalls):.2f}s"


@pytest.mark.posix_only
async def test_a_task_stop_does_not_stall_the_event_loop(tmp_path, monkeypatch):
    """``task stop`` on a job that traps SIGTERM waits out the grace without
    blocking the loop."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtin, "_KILL_GRACE", 0.6)
    ready = tmp_path / "ready"
    script = (
        "import signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"open({str(ready)!r}, 'w').close()\n"
        "time.sleep(30)\n"
    )
    out = await builtin.RunCommand().run(
        {
            "command": f"exec {shlex.quote(sys.executable)} -c {shlex.quote(script)}",
            "background": True,
        }
    )
    task_id = out.split()[1]
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not ready.exists():
        await anyio.sleep(0.02)
    assert ready.exists(), "the child never installed its SIGTERM handler"
    stalls: list[float] = []

    async def ticker() -> None:
        last = time.monotonic()
        while True:
            await anyio.sleep(0.02)
            now = time.monotonic()
            stalls.append(now - last)
            last = now

    stopped = ""
    try:
        async with anyio.create_task_group() as tg:
            tg.start_soon(ticker)
            try:
                stopped = await builtin.Task().run({"action": "stop", "id": task_id})
            finally:
                tg.cancel_scope.cancel()
    finally:
        await builtin.CodingTools().teardown()

    assert stopped == f"task {task_id}: stopped (exit -9)"
    assert max(stalls) < 0.3, f"event loop stalled: {max(stalls):.2f}s"


@pytest.mark.posix_only
async def test_a_cancelled_kill_group_async_still_sigkills_the_group(tmp_path, monkeypatch):
    """Cancellation inside the grace window must not leave a SIGTERM-ignoring
    group alive: the async kill still sends SIGKILL before re-raising."""
    import os
    import signal

    import anyio

    monkeypatch.setattr(builtin, "_KILL_GRACE", 5.0)
    child_pid_file = tmp_path / "child.pid"
    script = (
        "import signal, subprocess, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "child = subprocess.Popen(['/bin/sleep', '30'])\n"
        f"open({str(child_pid_file)!r}, 'w').write(str(child.pid))\n"
        "time.sleep(30)\n"
    )
    proc = builtin.subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=builtin.subprocess.DEVNULL,
        stderr=builtin.subprocess.DEVNULL,
        **builtin._spawn_kwargs(),
    )
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not child_pid_file.exists():
            await anyio.sleep(0.02)
        child_pid = int(child_pid_file.read_text())
        with anyio.move_on_after(0.3):
            await builtin._kill_group_async(proc.pid, proc)
        # The scope cancelled the grace wait; the group must be SIGKILLed.
        deadline = time.monotonic() + 5
        alive = True
        while time.monotonic() < deadline:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                alive = False
                break
            await anyio.sleep(0.02)
        assert not alive, "the child survived a cancelled _kill_group_async"
        assert proc.wait(5) == -signal.SIGKILL
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(5)


@pytest.mark.posix_only
async def test_a_cancelled_run_command_timeout_still_kills_its_group(tmp_path, monkeypatch):
    """Cancelling the caller during the timeout's grace window kills the
    process group instead of leaving it running."""
    import os

    import anyio

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtin, "_KILL_GRACE", 5.0)
    child_pid_file = tmp_path / "child.pid"
    script = (
        "import signal, subprocess, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "child = subprocess.Popen(['/bin/sleep', '30'])\n"
        f"open({str(child_pid_file)!r}, 'w').write(str(child.pid))\n"
        "time.sleep(30)\n"
    )
    with anyio.move_on_after(1.2):
        await builtin.RunCommand().run(
            {"command": f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}", "timeout": 0.4}
        )
    child_pid = int(child_pid_file.read_text())
    deadline = time.monotonic() + 5
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            alive = False
            break
        await anyio.sleep(0.02)
    assert not alive, "the child survived a cancelled run_command timeout"


@pytest.mark.posix_only
async def test_a_cancelled_running_run_command_kills_its_group(tmp_path, monkeypatch):
    """Cancelling a still-running foreground command kills its process
    group: a ``cmd &`` child must not survive until assembly teardown."""
    import os

    import anyio

    monkeypatch.chdir(tmp_path)
    pid_file = tmp_path / "child.pid"
    with anyio.move_on_after(0.5):
        await builtin.RunCommand().run(
            {"command": f"sleep 30 & echo $! > {pid_file}; wait", "timeout": 60}
        )
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not pid_file.exists():
        await anyio.sleep(0.02)
    assert pid_file.exists(), "the background child never wrote its pid"
    child_pid = int(pid_file.read_text())
    alive = True
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            alive = False
            break
        await anyio.sleep(0.02)
    assert not alive, "the background child survived a cancelled run_command"
    assert child_pid not in builtin._live_groups


@pytest.mark.posix_only
async def test_run_command_names_background_survivors_and_teardown_kills_them(
    tmp_path, monkeypatch
):
    """A command that returns while ``cmd &`` keeps running must not leak it:
    the result names the survivor, and the toolset teardown takes it down."""
    import os

    import anyio

    monkeypatch.chdir(tmp_path)
    with anyio.fail_after(10):
        out = await builtin.RunCommand().run(
            {"command": "sh -c 'sleep 30 & echo per-run-done'"}
        )

    assert "per-run-done" in out
    notes = [line for line in out.splitlines() if line.startswith("background:")]
    assert len(notes) == 1
    assert "1 process(es) still running" in notes[0]
    pid = int(notes[0].rsplit("pids ", 1)[1].rstrip(")"))

    await builtin.CodingTools().teardown()
    await anyio.sleep(0.1)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


async def test_run_command_reports_no_background_line_when_a_group_finishes(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    out = await builtin.RunCommand().run({"command": "echo done"})
    assert "done" in out
    assert "background:" not in out


@pytest.mark.posix_only
async def test_a_background_command_reports_running_and_stops(tmp_path, monkeypatch):
    """``background=true`` hands the command to a task: status names it,
    logs carry its output, and stop kills its whole group."""
    import anyio

    monkeypatch.chdir(tmp_path)
    out = await builtin.RunCommand().run(
        {"command": "echo bg-up; sleep 30", "background": True}
    )
    assert out.startswith("task ")
    assert out.endswith(f": running (in {tmp_path.resolve().as_posix()})")
    task_id = out.split()[1]
    task = builtin.Task()

    status = await task.run({"action": "status", "id": task_id})
    assert f"task {task_id}: running (pid " in status

    listing = await task.run({"action": "list"})
    assert f"task {task_id}: running (" in listing
    assert "echo bg-up; sleep 30" in listing

    await anyio.sleep(0.05)
    logs = await task.run({"action": "logs", "id": task_id})
    assert "bg-up" in logs

    stopped = await task.run({"action": "stop", "id": task_id})
    assert stopped == f"task {task_id}: stopped (exit -15)"

    status = await task.run({"action": "status", "id": task_id})
    assert f"task {task_id}: exited -15 after " in status


async def test_a_finished_background_command_reports_exit_zero_and_logs(
    tmp_path, monkeypatch
):
    import time

    import anyio

    monkeypatch.chdir(tmp_path)
    out = await builtin.RunCommand().run(
        {"command": "echo finished-ok", "background": True}
    )
    task_id = out.split()[1]
    task = builtin.Task()
    deadline = time.monotonic() + 5
    status = ""
    while time.monotonic() < deadline:
        status = await task.run({"action": "status", "id": task_id})
        if "exited" in status:
            break
        await anyio.sleep(0.02)

    assert f"task {task_id}: exited 0 after " in status
    assert "finished-ok" in await task.run({"action": "logs", "id": task_id})


async def test_task_reports_an_unknown_id(tmp_path):
    assert await builtin.Task().run({"action": "status", "id": "deadbeef"}) == (
        "(unknown task: deadbeef)"
    )


@pytest.mark.parametrize("action", ["status", "logs", "stop"])
async def test_task_requires_an_id(action):
    with pytest.raises(ValueError, match=f"id is required for {action}"):
        await builtin.Task().run({"action": action})


async def test_task_list_without_jobs_says_so():
    await builtin.CodingTools().teardown()
    assert await builtin.Task().run({"action": "list"}) == "(no tasks)"


@pytest.mark.posix_only
async def test_teardown_kills_a_running_job_and_clears_the_registry(
    tmp_path, monkeypatch
):
    import os

    monkeypatch.chdir(tmp_path)
    out = await builtin.RunCommand().run({"command": "sleep 30", "background": True})
    task_id = out.split()[1]
    job = builtin._default_task_service().job(task_id)
    assert job is not None
    pid = job.proc.pid

    await builtin.CodingTools().teardown()

    assert job.proc.poll() is not None
    assert builtin._default_task_service().list() == ()
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


async def test_background_jobs_reports_only_live_jobs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plugin = builtin.CodingTools()
    out = await builtin.RunCommand().run({"command": "sleep 30", "background": True})
    task_id = out.split()[1]
    assert plugin.background_jobs() == 1

    await builtin.Task().run({"action": "stop", "id": task_id})
    assert plugin.background_jobs() == 0


def test_every_tool_parameter_carries_a_description():
    """The wire schema is the model's only account of a parameter: a bare
    type tells it nothing about the value."""
    tools = [
        builtin.ReadFile(),
        builtin.WriteFile(),
        builtin.EditFile(),
        builtin.RunCommand(),
        builtin.Task(),
        builtin.Glob(),
        builtin.Grep(),
    ]
    for tool in tools:
        for name, prop in tool.parameters["properties"].items():
            assert prop.get("description"), f"{tool.name}.{name} has no description"


# --- the command policy -------------------------------------------------------


@pytest.mark.parametrize(
    ("command", "tool", "arguments"),
    [
        ("cat notes.txt", "read_file", {"path": "notes.txt"}),
        ("head notes.txt", "read_file", {"path": "notes.txt", "limit": 10}),
        ("head -n 20 notes.txt", "read_file", {"path": "notes.txt", "limit": 20}),
        ("ls", "glob", {"pattern": "*"}),
        ("ls src", "glob", {"pattern": "src/*"}),
        ("grep TODO notes.txt", "read_file", {"path": "notes.txt", "pattern": "TODO"}),
        (
            "grep -n TODO notes.txt",
            "read_file",
            {"path": "notes.txt", "pattern": "TODO"},
        ),
    ],
)
def test_the_command_policy_serves_a_simple_read(command, tool, arguments):
    verdict = builtin._command_policy(command)

    assert verdict is not None
    assert (verdict.action, verdict.tool, dict(verdict.arguments)) == (
        "serve",
        tool,
        arguments,
    )


@pytest.mark.parametrize(
    ("command", "replacement"),
    [
        ("sed -i 's/x/y/' notes.txt", "edit_file on notes.txt"),
        ("tee notes.txt", "write_file on notes.txt"),
        ("echo hi > notes.txt", "write_file on notes.txt"),
        ("printf x >> notes.txt", "write_file on notes.txt"),
    ],
)
def test_the_command_policy_denies_a_simple_write(command, replacement):
    verdict = builtin._command_policy(command)

    assert verdict is not None
    assert verdict.action == "deny"
    assert replacement in verdict.reason


@pytest.mark.parametrize(
    "command",
    [
        "cat << EOF > f.txt",
        "cat <<EOF > f.txt",
        "cat <<-EOF > f.txt",
        "python3 << 'PY'\nimport os\nprint(os.getcwd())\nPY",
        "bash <<EOF",
        'xargs <<< "hi"',
    ],
)
def test_the_command_policy_denies_heredoc_input(command):
    """A heredoc or a here-string feeds content into a command -- a file's
    text, an interpreter's script -- and that is the dedicated tools' work:
    the refusal names write_file."""
    verdict = builtin._command_policy(command)

    assert verdict is not None
    assert verdict.action == "deny"
    assert "write_file" in verdict.reason


@pytest.mark.parametrize(
    "command",
    [
        "echo $((1 << 3))",
        "echo $(( x << 2 ))",
        "echo $(( x << y ))",
        "git log",
        'git commit -m "a << b"',
        "grep '<<' src",
        "echo hi # a << b",
    ],
)
def test_the_command_policy_stays_out_of_shifts_and_quoted_text(command):
    """A left shift is an operator over numbers and a quoted ``<<`` is text:
    neither feeds a command."""
    assert builtin._command_policy(command) is None


@pytest.mark.parametrize(
    "command",
    [
        "cat x && (( 1 + 2 ))",
        "(( 1 + 2 )) && cat x",
        "(( 1 + 2 )) | cat x",
        "cat x | (( 1 + 2 ))",
        "cat x && (( $(rm -f marker) + 1 ))",
    ],
)
def test_the_command_policy_leaves_an_arithmetic_command_to_the_shell(command):
    """A ``((...))`` arithmetic command the split line must not lose: serving
    the surviving read would answer for a line bash runs differently, so the
    policy declines and the shell runs the line as written."""
    assert builtin._command_policy(command) is None


@pytest.mark.parametrize(
    "command",
    [
        "cat a.txt | python3 -c 'print(1)'",
        "grep -r x .",
        "ls -la",
        "sed 's/x/y/' notes.txt",
        "echo hi > /dev/null",
        "echo hi > /tmp/log",
        "make test",
        "cat *",
        "echo $(date) > f",
    ],
)
def test_the_command_policy_stays_out_of_everything_else(command):
    assert builtin._command_policy(command) is None


@pytest.mark.parametrize(
    "shell",
    [None, "bash", "zsh", "sh", "dash", "ksh", "ash"],
)
def test_the_command_policy_covers_the_bash_family(
    monkeypatch: pytest.MonkeyPatch, shell: str | None
) -> None:
    """The policy is a bash tokenizer (shlex) and covers the whole ``bash``
    family: ``zsh``, ``sh``, ``dash``, ``ksh`` and ``ash`` fold to family
    ``bash`` and get the same verdicts as ``bash`` -- ``COCO_SHELL=zsh``
    behaves like ``bash``."""
    if shell is None:
        monkeypatch.delenv("COCO_SHELL", raising=False)
        monkeypatch.setattr("os.name", "posix")
        assert builtin.shell_name() == "bash"
    else:
        monkeypatch.setenv("COCO_SHELL", shell)

    assert builtin._command_policy("cat notes.txt") == CommandVerdict(
        "serve", "read_file", {"path": "notes.txt"}
    )
    assert builtin._command_policy("echo hi > out.txt") == CommandVerdict(
        "deny", reason="shell file writes are intercepted: use write_file on out.txt"
    )
    assert builtin._command_policy("cd /tmp") == CommandVerdict(
        "deny", reason="run_command runs in cwd — set it instead of cd"
    )


@pytest.mark.parametrize("shell", ["powershell", "pwsh", "/opt/pwsh-bin-7.6/pwsh"])
def test_the_command_policy_declines_on_powershell(
    monkeypatch: pytest.MonkeyPatch, shell: str
) -> None:
    """The steering policy is a bash tokenizer (shlex); on the PowerShell
    family every name folds to it and the policy declines everything -- the
    loop's rules and the reviewer still apply there."""
    monkeypatch.setenv("COCO_SHELL", shell)
    assert builtin._command_policy("cat notes.txt") is None
    assert builtin._command_policy("cat << EOF > f.txt") is None
    assert builtin._command_policy("sed -i 's/x/y/' notes.txt && cat notes.txt") is None
    assert builtin._command_policy("echo hi > out.txt") is None
    assert builtin._command_policy("cd /tmp") is None
    assert builtin._command_policy("Set-Content x y") is None


# --- reader variants and chains -----------------------------------------------


def served(verdict):
    """A serve verdict flattened: every (tool, arguments) it names, in
    order, and its note."""
    flat = (verdict, *verdict.also)
    return [(serve.tool, dict(serve.arguments)) for serve in flat], verdict.reason


@pytest.mark.parametrize(
    ("command", "arguments"),
    [
        ("tail notes.txt", {"path": "notes.txt", "offset": -10}),
        ("tail -n 20 notes.txt", {"path": "notes.txt", "offset": -20}),
        ("tail -20 notes.txt", {"path": "notes.txt", "offset": -20}),
        ("tail -n +5 notes.txt", {"path": "notes.txt", "offset": 5}),
        ("tail +5 notes.txt", {"path": "notes.txt", "offset": 5}),
        ("sed -n '3,7p' notes.txt", {"path": "notes.txt", "offset": 3, "limit": 5}),
        ("sed -n '3p' notes.txt", {"path": "notes.txt", "offset": 3, "limit": 1}),
        ("sed -n '3,$p' notes.txt", {"path": "notes.txt", "offset": 3}),
        ("nl notes.txt", {"path": "notes.txt"}),
        ("awk '{print}' notes.txt", {"path": "notes.txt"}),
        ("awk 'NR>=5' notes.txt", {"path": "notes.txt", "offset": 5}),
        ("awk 'NR>=5 && NR<=10' notes.txt", {"path": "notes.txt", "offset": 5, "limit": 6}),
        ("awk 'NR<=10' notes.txt", {"path": "notes.txt", "offset": 1, "limit": 10}),
        ("cat 'a|b'", {"path": "a|b"}),
        ("cat notes.txt # a comment", {"path": "notes.txt"}),
    ],
)
def test_the_command_policy_serves_a_reader_variant_as_a_slice(command, arguments):
    """``tail``, ``sed -n``, ``nl`` and line-printing ``awk`` are reads the
    file tool can answer: a slice when the shape names one, the whole file
    otherwise."""
    calls, note = served(builtin._command_policy(command))

    assert calls == [("read_file", arguments)]
    assert note == ""


def test_the_command_policy_serves_a_multi_file_cat():
    calls, note = served(builtin._command_policy("cat a.txt b.txt"))

    assert calls == [("read_file", {"path": "a.txt"}), ("read_file", {"path": "b.txt"})]
    assert note == "one read per file: a.txt, b.txt"


@pytest.mark.parametrize(
    "command",
    [
        "tail -f notes.txt",
        "tail -c 100 notes.txt",
        "sed -n '7,3p' notes.txt",
        "sed -n '1,5p' a.txt b.txt",
        "nl -ba notes.txt",
        "awk '{print $2}' notes.txt",
        "cat -n notes.txt",
    ],
)
def test_the_command_policy_leaves_a_reader_it_cannot_slice_to_the_shell(command):
    """A read the policy cannot shape as a file slice still runs -- reads are
    safe, the serve is a courtesy."""
    assert builtin._command_policy(command) is None


@pytest.mark.parametrize(
    ("command", "calls"),
    [
        ("ls && cat notes.txt", [("glob", {"pattern": "*"}), ("read_file", {"path": "notes.txt"})]),
        ("cat a.txt; cat b.txt", [("read_file", {"path": "a.txt"}), ("read_file", {"path": "b.txt"})]),
        ("cat a.txt && cat b.txt", [("read_file", {"path": "a.txt"}), ("read_file", {"path": "b.txt"})]),
        ("cat a.txt || cat b.txt", [("read_file", {"path": "a.txt"}), ("read_file", {"path": "b.txt"})]),
        ("cat a.txt | head", [("read_file", {"path": "a.txt", "limit": 10})]),
        ("cat a.txt | head -50", [("read_file", {"path": "a.txt", "limit": 50})]),
        ("cat a.txt | tail -5", [("read_file", {"path": "a.txt", "offset": -5})]),
        ("cat a.txt | grep beta", [("read_file", {"path": "a.txt", "pattern": "beta"})]),
        (
            "cat a.txt b.txt | grep beta",
            [
                ("read_file", {"path": "a.txt", "pattern": "beta"}),
                ("read_file", {"path": "b.txt", "pattern": "beta"}),
            ],
        ),
        ("cat a.txt | sort -u", [("read_file", {"path": "a.txt"})]),
        ("cat a.txt | head -50 | grep x && ls", [("read_file", {"path": "a.txt"}), ("glob", {"pattern": "*"})]),
    ],
)
def test_the_command_policy_serves_a_chain_of_reads(command, calls):
    """A line is split on the separators and judged segment by segment: a
    chain of reads is served whole, a pipe's filter becoming the slice of
    the read it follows. The note names each segment and its tool."""
    got, note = served(builtin._command_policy(command))

    assert got == calls
    assert note.startswith("segments: ")
    assert all(f"→ {tool}" in note for tool in {tool for tool, _ in calls})


@pytest.mark.parametrize(
    "command",
    [
        "ls -la && cat notes.txt",
        "pwd && ls -la",
        "ls && git status",
        "cat a.txt && grep -r x .",
        "git log | head",
        "pytest | tail -5",
        "sleep 5 & echo hi",
    ],
)
def test_the_command_policy_leaves_a_chain_with_an_unread_segment_to_the_shell(command):
    """A segment the policy has no opinion on -- ``ls -la``, ``git``, a test
    run -- leaves the whole line to the shell: the shell has to run for it
    anyway."""
    assert builtin._command_policy(command) is None


# --- writer variants and chains -----------------------------------------------


@pytest.mark.parametrize(
    ("command", "guidance"),
    [
        ("sed -i 's/x/y/' notes.txt && cat notes.txt", "edit_file on notes.txt"),
        ("cat notes.txt && sed -ni 's/x/y/' notes.txt", "edit_file on notes.txt"),
        ("sed -i 's/x/y/' notes.txt & cat notes.txt", "edit_file on notes.txt"),
        ("sed -i 's/x/y/' notes.txt\ncat notes.txt", "edit_file on notes.txt"),
        ("cat notes.txt && tee other.txt", "write_file on other.txt"),
        ("echo x | tee notes.txt", "write_file on notes.txt"),
        ("echo x | tee -a notes.txt", "write_file on notes.txt"),
        ("make test 2>&1 | tee build.log", "write_file on build.log"),
        ("echo hi > notes.txt && ls", "write_file on notes.txt"),
        ("echo hi >> notes.txt; cat notes.txt", "write_file on notes.txt"),
        ("echo x <> notes.txt", "write_file on notes.txt"),
        ("cat notes.txt > other.txt && cat other.txt", "write_file on other.txt"),
        ("perl -pi -e 's/a/b/' notes.txt", "edits belong to edit_file"),
        ("perl -pi.bak -e 's/a/b/' notes.txt", "edits belong to edit_file"),
        ("perl -i -p -e 's/a/b/' notes.txt && cat notes.txt", "edits belong to edit_file"),
        ('python3 -c "open(\'f.txt\', \'w\').write(\'x\')"', "write files with write_file"),
        ("python -c 'open(\"f.txt\", \"a\").write(\"x\")'", "write files with write_file"),
        ("python3 -c 'open(\"f.txt\", mode=\"w\").write(\"x\")'", "write files with write_file"),
        ("python3.12 -c 'g = open(\"f\", \"wb\").write(b\"\")'", "write files with write_file"),
        ("ls && python3 -c 'open(\"f.txt\", \"w\").write(\"\")'", "write files with write_file"),
    ],
)
def test_the_command_policy_refuses_a_writer_in_any_segment(command, guidance):
    """The first refused segment refuses the line with its own reason: an
    in-place edit behind ``&&``, a ``tee`` behind a pipe, a redirect in a
    chain, ``perl -i``, interpreter code opening a file to write. The
    reason is one line of guidance naming the tool."""
    verdict = builtin._command_policy(command)

    assert verdict is not None
    assert verdict.action == "deny"
    assert guidance in verdict.reason
    assert "\n" not in verdict.reason


@pytest.mark.parametrize(
    "command",
    [
        "python3 -c 'print(1)'",
        "python3 -c 'print(open(\"r.txt\").read())'",
        "python3 -c 'open(\"r.txt\").read()'",
        "python3 -c 'print(1)' && ls",
        "perl -ne 'print if /i/' notes.txt",
        "perl -e 'print 1'",
        "echo x | grep x",
        "echo hi > /dev/null && cat notes.txt",
    ],
)
def test_the_command_policy_leaves_harmless_interpreter_code_to_the_shell(command):
    assert builtin._command_policy(command) is None


@pytest.mark.parametrize(
    "command",
    [
        "cd /tmp",  # alone
        "cd /tmp && ls",  # the evasion: a prefix before an allowed command
        "cd $HOME && rm -rf build",  # a dynamic target, before the tokenizer
        "ls && pushd /tmp",  # any position in the line
        "popd",
        "cd",  # bare: home is a directory change too
        "cd /tmp; cat notes.txt",
        '"cd" /tmp',  # the name quoted: the shell runs the same builtin
    ],
)
def test_the_command_policy_refuses_a_directory_change_in_any_segment(command):
    """``cd``, ``pushd`` and ``popd`` are denied wherever they sit in the
    line: the working directory is ``cwd``'s to declare, and a change
    inside the line would move the shell past that declaration."""
    verdict = builtin._command_policy(command)
    assert verdict is not None and verdict.action == "deny", command
    assert verdict.reason == "run_command runs in cwd — set it instead of cd", command


@pytest.mark.parametrize(
    "command",
    [
        "pwd",  # prints the directory: read-only, and useful
        "echo cd /tmp",  # the word as text
        "mkdir cd",  # a path named cd
        "cdrecord -v",  # a longer name
        "echo 'cd /tmp' && ls",  # quoted, before an allowed command
    ],
)
def test_the_command_policy_leaves_the_words_cd_pushd_popd_as_text(command):
    assert builtin._command_policy(command) is None, command


def test_the_command_policy_refuses_a_copy_or_move_onto_an_existing_path(tmp_path, monkeypatch):
    """``cp``/``mv`` whose target exists overwrite it -- write_file's work;
    onto a path that does not exist they create a file and run as written,
    a directory target being the one a source's name lands under."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "source.txt").write_text("source\n")
    (tmp_path / "existing.txt").write_text("old\n")
    (tmp_path / "target.txt").write_text("target\n")
    (tmp_path / "dir").mkdir()
    (tmp_path / "dir" / "source.txt").write_text("under dir\n")

    for command in ("cp source.txt existing.txt", "mv target.txt existing.txt", "cp source.txt dir/"):
        verdict = builtin._command_policy(command)
        assert verdict is not None and verdict.action == "deny", command
        assert verdict.reason == "write files with write_file", command
    for command in ("cp source.txt newdir/new.txt", "cp source.txt fresh.txt", "mv target.txt renamed.txt"):
        assert builtin._command_policy(command) is None, command


def test_the_command_policy_refuses_a_multi_source_copy_or_move_onto_an_existing_path(
    tmp_path, monkeypatch
):
    """Every source is checked against a directory destination: a later
    source must not hide an overwrite of an earlier one's existing file, and
    the ``-t`` / ``--target-directory`` forms name the destination directly."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a").write_text("a\n")
    (tmp_path / "b").write_text("b\n")
    (tmp_path / "c").write_text("c\n")
    (tmp_path / "fresh.txt").write_text("fresh\n")
    dir_ = tmp_path / "dir"
    dir_.mkdir()
    (dir_ / "a").write_text("under dir\n")

    for command in (
        "cp a b dir",
        "mv a b dir",
        "cp -r a b dir",
        "cp -t dir a",
        "cp -t dir a b",
        "cp --target-directory dir a",
        "cp --target-directory=dir a",
        "cp --target-directory=dir a b",
        "mv --target-directory dir a b",
        "mv --target-directory=dir a b",
        "cp a b fresh.txt",
    ):
        verdict = builtin._command_policy(command)
        assert verdict is not None and verdict.action == "deny", command
        assert verdict.reason == "write files with write_file", command
    for command in (
        "cp b c dir",
        "mv b c dir",
        "cp -r b c dir",
        "cp -t dir b",
        "cp -t dir b c",
        "cp --target-directory dir b",
        "cp --target-directory=dir b",
        "mv --target-directory=dir b c",
        "cp b c newfile.txt",
    ):
        assert builtin._command_policy(command) is None, command


async def test_the_command_policy_judges_a_copy_target_in_the_declared_directory(
    tmp_path, monkeypatch
):
    """``cp``/``mv`` targets resolve where the shell will look for them -- the
    declared ``cwd``, not the process's directory: under ``docs`` an
    overwrite of ``docs/b`` is refused and a root ``c`` is not, and with no
    declaration the reverse."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a").write_text("a\n")
    (tmp_path / "c").write_text("c\n")
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a").write_text("under docs\n")
    (docs / "b").write_text("b\n")

    def verdict(command: str, base: Path | None = None):
        got = builtin._command_policy(command, base)
        assert got is not None and got.action == "deny", command
        return got

    assert verdict("cp a b", docs).reason == "write files with write_file"
    assert builtin._command_policy("cp a c", docs) is None, "docs/c does not exist: the copy creates it"
    assert builtin._command_policy("cp a b") is None, "no b at the root: the copy creates it"
    assert verdict("cp a c").reason == "write files with write_file"

    tool = builtin.RunCommand(policy=builtin._command_policy)
    with pytest.raises(ValueError, match="write files with write_file"):
        await tool.run({"command": "cp a b", "cwd": "docs"})
    assert (docs / "b").read_text() == "b\n", "the shell never ran"
    out = await tool.run({"command": "cp a fresh.txt", "cwd": "docs"})
    assert out.startswith("exit 0")
    assert (docs / "fresh.txt").read_text() == "under docs\n"


def test_the_command_policy_judges_the_head_behind_a_stream_redirect(tmp_path, monkeypatch):
    """A stream redirect moves a stream, it does not hide the command: the
    writer behind ``2>/dev/null``/``2>&1`` is judged like the bare one, with
    the redirect out of the words -- ``sed -i`` names the file it edits, not
    ``/dev/null``."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f").write_text("x\n")
    (tmp_path / "a").write_text("a\n")
    (tmp_path / "b").write_text("b\n")

    for command, guidance in [
        ("sed -i 's/x/y/' f 2>/dev/null", "use edit_file on f for an exact-match replacement"),
        ("echo x | tee f 2>/dev/null", "use write_file on f"),
        ("cp a b 2>/dev/null", "write files with write_file"),
        ('python3 -c "open(\'f\',\'w\')" 2>&1', "write files with write_file"),
        ("curl -d x https://example.com/ 2>/dev/null", "uploads are not supported here"),
        ("wget https://example.com/ > f", "fetch pages with web_fetch"),
    ]:
        verdict = builtin._command_policy(command)
        assert verdict is not None and verdict.action == "deny", command
        assert guidance in verdict.reason, command


def test_the_command_policy_judges_a_writer_behind_an_input_redirect(tmp_path, monkeypatch):
    """An input redirect feeds stdin, it does not hide the command: the
    writer behind ``< /dev/null`` is denied like the bare one, naming its
    replacement, while a fed reader is neither served nor refused."""
    monkeypatch.chdir(tmp_path)
    for command, guidance in [
        ("tee out.txt < /dev/null", "use write_file on out.txt"),
        ("sed -i s/a/b/ f.txt < /dev/null", "use edit_file on f.txt for an exact-match replacement"),
        ("dd of=out.txt < /dev/null", "use write_file on out.txt"),
        ("sort -o out.txt in.txt < /dev/null", "use write_file on out.txt"),
        ("perl -pi -e 's/a/b/' f.txt < /dev/null", "edit_file"),
        ("""python3 -c "open('f','w')" < /dev/null""", "write files with write_file"),
    ]:
        verdict = builtin._command_policy(command)
        assert verdict is not None and verdict.action == "deny", command
        assert guidance in verdict.reason, command
    assert builtin._command_policy("cat notes.txt < /dev/null") is None
    calls, _ = served(builtin._command_policy("cat notes.txt"))
    assert calls == [("read_file", {"path": "notes.txt"})]


def test_the_command_policy_reads_every_write_redirect_spelling(tmp_path, monkeypatch):
    """``2>&1``, ``>|``, ``&>`` and ``&>>`` are the write redirect with a
    stream moved along or the clobber forced: the line is not cut at their
    ``&``/``|``, and the file is refused as ``>`` would be."""
    for command in ("echo hi > f 2>&1", "echo hi >| f", "echo hi &> f", "echo hi &>> f"):
        verdict = builtin._command_policy(command)
        assert verdict is not None and verdict.action == "deny", command
        assert verdict.reason == "shell file writes are intercepted: use write_file on f", command
    verdict = builtin._command_policy("cat a | tee f 2>&1 | cat")
    assert verdict is not None and verdict.action == "deny"
    assert verdict.reason == "shell file writes are intercepted: use write_file on f"


@pytest.mark.parametrize(
    "command",
    [
        "head f.txt > out.txt",
        "head f.txt >> out.txt",
        "ls > out.txt",
        "grep x f.txt > out.txt",
        "tail -n 5 f.txt > out.txt",
        "sed -n '1,2p' f.txt > out.txt",
        "awk '1' f.txt > out.txt",
    ],
)
def test_the_command_policy_refuses_a_served_read_with_a_write_redirect(command):
    """A reader the policy serves (``head``, ``tail``, ``ls``, ``grep``,
    ``sed -n``, ``awk``) with a write redirect is refused with ``write_file``
    named, like ``cat``'s: the serve bypasses the shell, so the target would
    silently never be written. An exempt-only target stays the shell's, and
    a read without the redirect still serves."""
    verdict = builtin._command_policy(command)
    assert verdict is not None and verdict.action == "deny", command
    assert verdict.reason == "shell file writes are intercepted: use write_file on out.txt", command
    head_verdict = builtin._command_policy("head f.txt")
    ls_verdict = builtin._command_policy("ls")
    assert head_verdict is not None and head_verdict.action == "serve"
    assert ls_verdict is not None and ls_verdict.action == "serve"


def test_the_command_policy_leaves_a_served_read_with_an_exempt_redirect_to_the_shell():
    """The exempt prefixes keep their meaning under a served reader: the
    shell runs the line and writes the target, and a reader the policy does
    not serve (a plain ``sed`` transform) keeps the redirect as the shell's
    business."""
    assert builtin._command_policy("head f.txt > /tmp/out.txt") is None
    assert builtin._command_policy("sed 's/x/y/' f.txt > out.txt") is None


def test_the_command_policy_serves_a_read_with_its_stream_moved_along():
    """The other side of the stream redirect: a read that only silences its
    stderr is still the read, served plain -- and piped into a filter, the
    filter's view still rides it."""
    calls, _ = served(builtin._command_policy("cat notes.txt 2>/dev/null"))
    assert calls == [("read_file", {"path": "notes.txt"})]
    calls, _ = served(builtin._command_policy("cat notes.txt 2>&1 | grep beta"))
    assert calls == [("read_file", {"path": "notes.txt", "pattern": "beta"})]


def test_the_command_policy_filters_only_the_pipeline_feeding_it():
    """A filter's view rides the reads its pipe feeds it -- the contiguous
    pipeline, never a segment a ``&&`` started before: ``cat a && cat b |
    grep x`` reads a plain and b with the pattern."""
    calls, note = served(builtin._command_policy("cat a.txt && cat b.txt | grep beta"))

    assert calls == [("read_file", {"path": "a.txt"}), ("read_file", {"path": "b.txt", "pattern": "beta"})]
    assert note == "segments: cat a.txt → read_file; cat b.txt → read_file; grep beta applied"
    calls, _ = served(builtin._command_policy("cat a.txt | cat b.txt | grep beta"))
    assert calls == [
        ("read_file", {"path": "a.txt", "pattern": "beta"}),
        ("read_file", {"path": "b.txt", "pattern": "beta"}),
    ], "the whole pipeline feeds the filter"


def test_the_command_policy_reads_a_hash_without_a_space_as_part_of_the_name():
    """``#`` opens a comment after whitespace only: ``notes.txt#backup`` is
    one name, served as that file -- the tokenizer no longer cuts it at the
    ``#`` and serves a file the shell would not have read."""
    calls, note = served(builtin._command_policy("cat notes.txt#backup"))

    assert calls == [("read_file", {"path": "notes.txt#backup"})]
    assert note == ""
    calls, _ = served(builtin._command_policy("cat notes.txt # the backup"))
    assert calls == [("read_file", {"path": "notes.txt"})]


@pytest.mark.parametrize(
    "command",
    [
        "FOO=1 cd /tmp && ls",  # an assignment before it
        'FOO="a b" cd /tmp',  # a quoted value
        "A=1 B=2 cd /tmp",
        "builtin cd /tmp",
        "command cd /tmp",
        "exec cd /tmp",
        "env cd /tmp",
        "env -i cd /tmp",
        "env -u FOO cd /tmp",
        "env FOO=1 cd /tmp",
        "command env FOO=1 cd /tmp",
        "(cd /tmp && ls)",  # a subshell
        "{ cd /tmp; }",  # a group
        "cd$IFS/tmp",  # the separator expanded
        "ls && FOO=1 pushd /tmp",
    ],
)
def test_the_command_policy_refuses_a_directory_change_behind_its_wrappers(command):
    """``cd``/``pushd``/``popd`` behind assignments, the ``builtin``/
    ``command``/``exec``/``env`` prefixes, a subshell's ``(`` or a group's
    ``{`` -- and one whose separator is an expansion -- is the same
    directory change, refused with ``cwd`` named."""
    verdict = builtin._command_policy(command)
    assert verdict is not None and verdict.action == "deny", command
    assert verdict.reason == "run_command runs in cwd — set it instead of cd", command


@pytest.mark.parametrize("command", ["eval cd /tmp", "bash -c 'cd /tmp'", "sh -c 'cd /tmp && ls'"])
def test_the_command_policy_leaves_a_wrapped_cd_to_the_loop_rules(command):
    """``eval`` and a nested ``bash -c`` hand their text to another shell:
    the policy reads this line's words, not that shell's, and the loop's
    command rules and the gate are what see the call."""
    assert builtin._command_policy(command) is None, command


@pytest.mark.parametrize(
    "command",
    [
        "echo cd /tmp",  # the word as text
        "FOO=1 echo cd /tmp",  # an assignment before an allowed command
        "env echo cd",  # env before an allowed command
        "env -i FOO=1 ls",  # env's options and assignments, then a listing
        "echo '(cd /tmp)'",  # the subshell quoted
        "cdrecord -v",  # a longer name
        "FOO=1 cdrecord -v",
        "FOO=1 mkdir cd",
    ],
)
def test_the_command_policy_leaves_the_wrapped_non_change_alone(command):
    assert builtin._command_policy(command) is None, command


def test_the_command_policy_folds_dotdots_before_the_exempt_check():
    """The exempt prefixes read after ``..`` is folded: ``/tmp/../etc/passwd``
    is ``/etc/passwd``, refused; ``/tmp/log`` and ``/dev/null`` stay exempt."""
    verdict = builtin._command_policy("echo x > /tmp/../etc/passwd")
    assert verdict is not None and verdict.action == "deny"
    assert verdict.reason == "shell file writes are intercepted: use write_file on /tmp/../etc/passwd"
    assert builtin._command_policy("echo x > /tmp/log") is None
    assert builtin._command_policy("echo x > /dev/null") is None
    assert builtin._command_policy("echo x 2> /dev/null") is None


def test_the_command_policy_resolves_the_exempt_target_before_checking():
    """The exempt check runs on the resolved target: a write through
    ``/proc/self/root/...`` or onto ``/dev/shm/...`` resolves outside the
    character devices and the temp directory, so it is refused; ``/dev/null``
    and ``/tmp/...`` stay exempt."""
    for command in ("echo x > /proc/self/root/etc/passwd", "echo x > /dev/shm/x"):
        verdict = builtin._command_policy(command)
        assert verdict is not None and verdict.action == "deny", command
        assert "write_file" in verdict.reason, command
    assert builtin._command_policy("echo x > /dev/null") is None
    assert builtin._command_policy("echo x > /tmp/log") is None


@pytest.mark.parametrize(
    "command",
    [
        "ls /",
        "ls /tmp",
        "ls ~",
        "cat ~/x",
        "cat /etc/hosts",
        "head /etc/hosts",
        "tail -n 5 /etc/hosts",
        "grep root /etc/passwd",
        "sed -n '1,3p' /etc/hosts",
        "awk '{print}' ~/x",
        "nl /etc/hosts",
        "ls && cat ~/x",
    ],
)
def test_the_command_policy_leaves_absolute_and_home_operands_to_the_shell(command):
    """The file tools resolve against the working tree: an absolute or
    ``~``-relative operand would be served from the wrong place or raise.
    Serving is a courtesy -- the shell runs the command as written."""
    assert builtin._command_policy(command) is None, command


@pytest.mark.parametrize(
    "command",
    [
        "cat <<$EOF > f\nhello\nEOF",
        "cat <<${EOF} > f\nhello\nEOF",
        "cat <<2 > f\nhello\n2",
        "cat f <<< $var",
        "xargs <<< ${items}",
    ],
)
def test_the_command_policy_denies_a_heredoc_with_a_variable_delimiter(command):
    """The delimiter may be ``$NAME``, ``${NAME}`` or a digit: the operator
    still feeds content, and the refusal names ``write_file``."""
    verdict = builtin._command_policy(command)

    assert verdict is not None and verdict.action == "deny", command
    assert "write_file" in verdict.reason, command


@pytest.mark.parametrize(
    "command",
    [
        ": > f",  # truncation, the idiom
        "true > f",
        "false > f",
        "> f",  # the redirect alone
        "dd if=a of=f",
        "sort a -o f",
        "sort -o f a",
        "sort --output f a",
        "sort --output=f a",
        "sort -of a",
        "sort -of",
        "sort a -of",
        "sort -nof a",
        "dd if=a of=f 2>/dev/null",
    ],
)
def test_the_command_policy_refuses_a_write_without_a_writer_word(command):
    """A redirect from a command that writes nothing else (``: > f``) and a
    file named by an operand (``dd of=``, ``sort -o``, including the attached
    ``-oFILE`` spelling) are writes like any other, refused with ``write_file``
    named; a target under the exempt prefixes stays the shell's."""
    verdict = builtin._command_policy(command)

    assert verdict is not None and verdict.action == "deny", command
    assert verdict.reason == "shell file writes are intercepted: use write_file on f", command
    assert builtin._command_policy("dd if=a of=/dev/null") is None
    assert builtin._command_policy("sort --help") is None
    assert builtin._command_policy("sort -o/tmp/a f") is None
    assert builtin._command_policy("dd --help") is None


@pytest.mark.parametrize(
    "command",
    [
        "cat f | sort --output=f",
        "cat f | sort -of",
        "cat f | sort --output f",
        "cat f | sort -o f",
        "cat f | sort -u -of",
    ],
)
def test_the_command_policy_refuses_a_sort_write_behind_a_pipe(command):
    """A piped ``sort`` writing to a file is judged as a write before the
    filter shortcut, whatever spelling names the output file -- the serve
    must never report the segment as not applied while the shell overwrites
    its target."""
    verdict = builtin._command_policy(command)

    assert verdict is not None and verdict.action == "deny", command
    assert verdict.reason == "shell file writes are intercepted: use write_file on f", command
    assert "not applied" not in verdict.reason, command


@pytest.mark.parametrize(
    "command",
    [
        "cat notes.txt | sed -i 's/ORIGINAL/CHANGED/'",
        "cat notes.txt | sed -i.bak 's/a/b/'",
        "cat notes.txt | sed --in-place 's/a/b/'",
    ],
)
def test_the_command_policy_refuses_a_piped_sed_in_place_without_a_file_operand(command):
    """A piped ``sed -i`` with no file operand names no target: GNU sed exits
    with ``no input files`` and edits nothing. The policy still refuses the
    segment with the ``edit_file`` guidance rather than letting the empty
    operand list pass it as a filter; the unpiped form without a file is left
    to the shell's own missing-operand error."""
    verdict = builtin._command_policy(command)

    assert verdict is not None and verdict.action == "deny", command
    assert verdict.reason == "edits belong to edit_file", command
    assert builtin._command_policy("sed -i 's/a/b/'") is None
    assert builtin._command_policy("sed -i.bak 's/a/b/'") is None


async def test_run_command_refuses_a_sort_write_behind_a_pipe(tmp_path, monkeypatch):
    """The shell never runs a piped ``sort --output``/``-oFILE``: the victim
    file keeps its bytes and the call names ``write_file``."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("b\na\n")
    (tmp_path / "victim.txt").write_text("ORIGINAL\n")
    tool = builtin.RunCommand(policy=builtin._command_policy)

    for command in (
        "cat notes.txt | sort --output=victim.txt",
        "cat notes.txt | sort -ovictim.txt",
    ):
        with pytest.raises(ValueError, match=r"use write_file on victim\.txt"):
            await tool.run({"command": command})
        assert (tmp_path / "victim.txt").read_text() == "ORIGINAL\n", command


@pytest.mark.posix_only
async def test_run_command_strips_a_padded_cwd_and_refuses_an_unknown_home(
    tmp_path, monkeypatch
):
    """``" docs "`` is ``docs``; ``~nosuchuser`` has no home to expand to and
    is refused like any path that is no directory, not a traceback."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "docs").mkdir()

    out = await builtin.RunCommand().run({"command": "pwd", "cwd": "  docs \t"})
    assert out == f"exit 0 (in {(tmp_path / 'docs').resolve().as_posix()})\nstdout:\n{(tmp_path / 'docs').resolve().as_posix()}\n"

    with pytest.raises(ValueError, match="cwd '~nosuchuser' does not exist or is not a directory"):
        await builtin.RunCommand().run({"command": "pwd", "cwd": "~nosuchuser"})


# --- curl and wget --------------------------------------------------------------


def test_the_command_policy_serves_a_plain_curl_through_web_fetch():
    """``curl`` of a URL is a fetch: the policy serves it through
    ``web_fetch``, the silent, location and header flags reading as the GET
    they are, and the note says the shell stayed out."""
    for command in (
        "curl -s https://example.com/",
        "curl -sSL https://example.com/",
        "curl -s -L https://example.com/ -H 'Accept: text/html'",
        "curl -s https://example.com/ | head -50",
        "curl -s https://example.com/ | grep -i '<title>'",
    ):
        calls, note = served(builtin._command_policy(command))

        assert calls == [("web_fetch", {"url": "https://example.com/"})], command
        assert note.startswith("run_command does not fetch URLs") or "→ web_fetch" in note


@pytest.mark.parametrize(
    ("command", "guidance"),
    [
        ("curl -X POST https://example.com/", "uploads are not supported here"),
        ("curl -XPOST https://example.com/", "uploads are not supported here"),
        ("curl -d 'x=1' https://example.com/", "uploads are not supported here"),
        ("curl --data-urlencode 'a=b' https://example.com/", "uploads are not supported here"),
        ("curl -F 'f=@x' https://example.com/", "uploads are not supported here"),
        ("curl -T upload.bin https://example.com/", "uploads are not supported here"),
        ("curl -s https://example.com/ && curl -d x https://example.com/", "uploads are not supported here"),
        ("curl -s -o page.html https://example.com/", "fetch pages with web_fetch"),
        ("curl -O https://example.com/", "fetch pages with web_fetch"),
        ("wget https://example.com/", "fetch pages with web_fetch"),
        ("wget -qO- https://example.com/", "fetch pages with web_fetch"),
        ("wget -m https://example.com/", "fetch pages with web_fetch"),
        ("curl -s https://example.com/ && wget https://example.org/", "fetch pages with web_fetch"),
    ],
)
def test_the_command_policy_refuses_curl_sending_or_writing_and_wget(command, guidance):
    """A ``curl`` that sends data or writes a file, and every ``wget`` (it
    writes the page to a file by nature), is refused with ``web_fetch``
    named -- one line, no recap of the command."""
    verdict = builtin._command_policy(command)

    assert verdict is not None
    assert verdict.action == "deny"
    assert verdict.reason.startswith("fetch pages with web_fetch")
    assert verdict.reason.endswith(guidance)
    assert "\n" not in verdict.reason


@pytest.mark.parametrize(
    "command",
    [
        "curl -u a:b https://example.com/",
        "curl -K cfg https://example.com/",
        "curl example.com/",
        "curl -s $URL",
    ],
)
def test_the_command_policy_leaves_a_curl_it_cannot_read_to_the_shell(command):
    """A flag the policy does not know, a URL without a scheme, an expansion:
    the line runs as written."""
    assert builtin._command_policy(command) is None


async def test_run_command_serves_through_the_named_tool(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("alpha\nbeta\n")
    tool = builtin.RunCommand(
        servants={"read_file": builtin.ReadFile()}, policy=builtin._command_policy
    )

    out = await tool.run({"command": "cat notes.txt"})

    assert out == (
        f"[served by read_file] (in {tmp_path.resolve().as_posix()})\nalpha\nbeta\n{footer('alpha\nbeta\n')}"
    ), "the shell never ran"


async def test_run_command_serves_a_chain_through_the_named_tools(tmp_path, monkeypatch):
    """A chain of reads is served whole: one ``[served by …]`` line naming
    every servant and the segments, then each result in order."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("alpha\n")
    (tmp_path / "other.txt").write_text("beta\n")
    read = builtin.ReadFile()
    tool = builtin.RunCommand(
        servants={"read_file": read, "glob": builtin.Glob()}, policy=builtin._command_policy
    )

    out = await tool.run({"command": "cat notes.txt && ls"})

    assert out == (
        "[served by read_file, glob — segments: cat notes.txt → read_file; ls → glob] "
        f"(in {tmp_path.resolve().as_posix()})\n"
        f"alpha\n{footer('alpha\n')}\n\n"
        "notes.txt\nother.txt"
    )


async def test_run_command_serves_a_pipe_as_a_slice(tmp_path, monkeypatch):
    """``cat f | grep x`` is a pattern read; the filter's note says it was
    applied."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("alpha\nbeta\n")
    tool = builtin.RunCommand(
        servants={"read_file": builtin.ReadFile()}, policy=builtin._command_policy
    )

    out = await tool.run({"command": "cat notes.txt | grep beta"})

    assert out == (
        "[served by read_file — segments: cat notes.txt → read_file; grep beta applied] "
        f"(in {tmp_path.resolve().as_posix()})\n"
        "notes.txt:2: beta"
    )


async def test_run_command_serves_a_curl_through_web_fetch(tmp_path, monkeypatch):
    """A plain ``curl`` is a fetch: ``web_fetch`` answers, under a line that
    says the shell does not fetch URLs."""
    monkeypatch.chdir(tmp_path)
    fetch = builtin.WebFetchTool(fetch=lambda url: f"page of {url}")
    tool = builtin.RunCommand(
        servants={"web_fetch": fetch}, policy=builtin._command_policy
    )

    out = await tool.run({"command": "curl -s https://example.com/ | head -50"})

    assert out == (
        "[served by web_fetch — segments: curl -s https://example.com/ → web_fetch; "
        f"head -50 not applied] (in {tmp_path.resolve().as_posix()})\n"
        "page of https://example.com/"
    )


async def test_run_command_refuses_a_writer_in_a_chain(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("port = 3000\n")
    tool = builtin.RunCommand(policy=builtin._command_policy)

    with pytest.raises(ValueError, match=r"use edit_file on notes\.txt"):
        await tool.run({"command": "sed -i 's/3000/8080/' notes.txt && cat notes.txt"})

    assert (tmp_path / "notes.txt").read_text() == "port = 3000\n", "the shell never ran"


async def test_run_command_refuses_an_intercepted_write(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tool = builtin.RunCommand(policy=builtin._command_policy)

    with pytest.raises(ValueError, match=r"use edit_file on notes\.txt"):
        await tool.run({"command": "sed -i 's/x/y/' notes.txt"})


async def test_run_command_refuses_heredoc_input(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tool = builtin.RunCommand(policy=builtin._command_policy)

    with pytest.raises(ValueError, match=r"heredoc input is intercepted: .*write_file"):
        await tool.run({"command": "cat << EOF\nhello\nEOF\n> f.txt"})

    assert not (tmp_path / "f.txt").exists(), "the shell never ran"


async def test_the_assembled_run_command_serves_a_simple_read(tmp_path, monkeypatch):
    """The built-in hookimpl rides the real pluggy relay: the assembled
    ``run_command`` carries the policy its plugin registered."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("alpha\n")
    plan = plan_of(builtin.CodingTools)

    async with assembly(plan) as (ctx, asm):
        await asm.setup_all()
        tools = [tool for contributed in ctx.hook.tools(session=SESSION, spec=SPEC) for tool in contributed]
        command = next(tool for tool in tools if tool.name == "run_command")
        out = await command.run({"command": "cat notes.txt"})

    assert out == f"[served by read_file] (in {tmp_path.resolve().as_posix()})\nalpha\n{footer('alpha\n')}"


async def test_intercept_commands_false_turns_the_policy_off(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = AppConfig(plugin_config={"CodingTools": {"intercept_commands": False}})
    plan = plan_of(builtin.CodingTools, config=config)

    async with assembly(plan, config=config) as (ctx, asm):
        await asm.setup_all()
        tools = [tool for contributed in ctx.hook.tools(session=SESSION, spec=SPEC) for tool in contributed]
        command = next(tool for tool in tools if tool.name == "run_command")
        out = await command.run({"command": "echo hi > out.txt"})

    assert out.startswith("exit 0")
    assert (tmp_path / "out.txt").read_text() == "hi\n", "the shell ran as written"


@pytest.mark.parametrize(
    ("section", "field"),
    [
        ({"timeout_cap": 0}, "$.timeout_cap"),
        ({"timeout_cap": -5}, "$.timeout_cap"),
        ({"timeout_cap": "x"}, "$.timeout_cap"),
        ({"intercept_commands": "no"}, "$.intercept_commands"),
    ],
    ids=["cap-zero", "cap-negative", "cap-as-word", "switch-as-word"],
)
async def test_a_value_the_spec_refuses_is_a_configuration_error(section: dict, field: str):
    """The section converts through ``ToolsConfig`` before any setup: a cap
    that is not a positive number or a switch that is not a boolean names
    the plugin and the field -- where the toolset used to keep its default
    and assemble anyway."""
    with pytest.raises(ConfigError) as exc:
        real_ctx(builtin.CodingTools, config=AppConfig(plugin_config={"CodingTools": section}))

    assert "plugin 'CodingTools' configuration failed validation" in str(exc.value)
    assert field in str(exc.value)


async def test_a_numeric_string_timeout_cap_converts(tmp_path, monkeypatch):
    """``timeout_cap: "5"`` lands in the float field, as in every declared
    section: the quoted cap is the one ``run_command`` enforces."""
    monkeypatch.chdir(tmp_path)
    config = AppConfig(plugin_config={"CodingTools": {"timeout_cap": "5"}})

    async with assembly(plan_of(builtin.CodingTools, config=config), config=config) as (ctx, asm):
        await asm.setup_all()
        tools = [tool for contributed in ctx.hook.tools(session=SESSION, spec=SPEC) for tool in contributed]
        command = next(tool for tool in tools if tool.name == "run_command")
        out = await command.run({"command": "true", "timeout": 6})

    assert out.startswith("(timeout capped at 5s of the requested 6s")


async def test_read_file_searches_with_a_pattern(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("alpha\nbeta\nalpha two\n")

    out = await builtin.ReadFile().run({"path": "notes.txt", "pattern": "^alpha"})

    assert out == "notes.txt:1: alpha\nnotes.txt:3: alpha two"


async def test_read_file_search_reports_no_hits_and_a_bad_pattern(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("alpha\n")

    assert await builtin.ReadFile().run({"path": "notes.txt", "pattern": "zzz"}) == (
        "(no matches)"
    )
    with pytest.raises(ValueError, match="invalid pattern"):
        await builtin.ReadFile().run({"path": "notes.txt", "pattern": "("})


async def test_read_file_refuses_an_oversized_file_before_reading_it(
    tmp_path, monkeypatch
):
    """The output caps apply only after the whole file is read, so an
    oversized file would push several times its size through memory for a
    capped answer; the read is refused up front, with guidance instead."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtin, "_FILE_BYTES", 8)
    (tmp_path / "huge.txt").write_text("0123456789\n")
    for arguments in ({"path": "huge.txt"}, {"path": "huge.txt", "pattern": "0"}):
        with pytest.raises(ValueError, match="over the 8-byte limit"):
            await builtin.ReadFile().run(dict(arguments))


async def test_read_file_search_stops_at_the_hit_cap(tmp_path, monkeypatch):
    """The pattern search keeps at most _HITS matches; one extra match only
    sets the stopped note, and no further lines are collected."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtin, "_HITS", 2)
    (tmp_path / "many.txt").write_text("a\na\na\na\n")
    out = await builtin.ReadFile().run({"path": "many.txt", "pattern": "a"})
    assert out == "many.txt:1: a\nmany.txt:2: a\n(stopped at 2 hits)"


async def test_read_file_lists_a_directory_with_a_glob(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("")
    (tmp_path / "src" / "b.txt").write_text("")

    assert await builtin.ReadFile().run({"path": "src", "glob": "*.py"}) == "src/a.py"
    with pytest.raises(ValueError, match="not a directory"):
        await builtin.ReadFile().run({"path": "src/a.py", "glob": "*.py"})


async def test_read_file_reads_a_line_range(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("1\n2\n3\n4\n5\n")

    out = await builtin.ReadFile().run({"path": "notes.txt", "offset": 2, "limit": 2})

    assert out == "2\n3"
    with pytest.raises(ValueError, match="offset must be a non-zero integer"):
        await builtin.ReadFile().run({"path": "notes.txt", "offset": 0})


async def test_read_file_reads_the_last_lines_with_a_negative_offset(tmp_path, monkeypatch):
    """A negative ``offset`` starts that many lines before the end -- the
    shape ``tail -n`` is served as -- and still takes a ``limit``; a partial
    view either way, so no digest."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("1\n2\n3\n4\n5\n")

    assert await builtin.ReadFile().run({"path": "notes.txt", "offset": -2}) == "4\n5"
    assert await builtin.ReadFile().run({"path": "notes.txt", "offset": -4, "limit": 2}) == "2\n3"
    assert await builtin.ReadFile().run({"path": "notes.txt", "offset": -50}) == "1\n2\n3\n4\n5"


async def test_a_line_range_read_carries_no_digest(tmp_path, monkeypatch):
    """A partial view is not the whole file, so it prints no digest footer:
    the value cannot be consumed as expected_digest."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("1\n2\n3\n4\n5\n")
    out = await builtin.ReadFile().run({"path": "f.txt", "offset": 2, "limit": 2})
    assert out == "2\n3"
    assert "sha256" not in out


async def test_read_file_refuses_a_directory_and_names_the_tools(tmp_path, monkeypatch):
    """A directory is neither a file to read nor one to search: both calls
    refuse in one line naming the tool that lists directories, instead of
    the raw ``[Errno 21] Is a directory`` a pattern search used to surface.
    The ``glob`` argument still lists it."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("alpha\n")
    refusal = "src is a directory — read_file reads files; glob lists directories"

    with pytest.raises(ValueError, match=refusal):
        await builtin.ReadFile().run({"path": "src"})
    with pytest.raises(ValueError, match=refusal):
        await builtin.ReadFile().run({"path": "src", "pattern": "alpha"})
    assert await builtin.ReadFile().run({"path": "src", "glob": "*.py"}) == "src/a.py"


async def test_grep_searches_the_one_file_its_path_names(tmp_path, monkeypatch):
    """A ``path`` that is a file is searched directly, in the same
    path:line: shape: a file rglobs to nothing, so the call used to answer
    ``(no matches)`` for a pattern the file carries."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "notes.txt").write_text("alpha one\nbeta two\nalpha three\n")
    (tmp_path / "src" / "other.txt").write_text("alpha elsewhere\n")

    out = await builtin.Grep().run({"pattern": "alpha", "path": "notes.txt"})

    assert out == "notes.txt:1: alpha one\nnotes.txt:3: alpha three"
    assert await builtin.Grep().run({"pattern": "zebra", "path": "notes.txt"}) == "(no matches)"


def test_tool_descriptions_state_their_hard_limits():
    """A limit the model cannot see is a limit it walks into: every cap the
    tool enforces is stated where the model reads it."""
    assert "2000 lines" in builtin.ReadFile().description
    assert "200 matches" in builtin.ReadFile().description
    assert "180 s" in builtin.RunCommand().description
    assert "background=true" in builtin.RunCommand().description
    assert "200 entries" in builtin.Glob().description
    assert "200 hits" in builtin.Grep().description


async def test_edit_file_names_the_whitespace_only_mismatch(tmp_path, monkeypatch):
    """The common miss is whitespace the caller cannot see: the error names
    the block that matches after stripping each line, with the file's own
    lines so the next attempt can copy them verbatim."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.py").write_text("alpha\ndef beta():\n    return 1\n")

    with pytest.raises(ValueError, match="lines 2-3 match after stripping whitespace") as raised:
        await builtin.EditFile().run(
            {"path": "f.py", "old_string": "def beta():\n  return 1", "new_string": "x"}
        )
    assert "2: 'def beta():'" in str(raised.value)
    assert "3: '    return 1'" in str(raised.value)


async def test_edit_file_names_the_closest_line_when_nothing_matches(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.py").write_text("alpha\ndef delta():\n    return 1\n")

    with pytest.raises(ValueError, match="the closest line is 2") as raised:
        await builtin.EditFile().run(
            {"path": "f.py", "old_string": "def gamma():", "new_string": "x"}
        )
    assert "'def delta():'" in str(raised.value)


async def test_edit_file_names_the_lines_of_each_ambiguous_match(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("x\ny\nx\n")

    with pytest.raises(ValueError, match=r"matches 2 times .*lines 1, 3"):
        await builtin.EditFile().run(
            {"path": "f.txt", "old_string": "x", "new_string": "b"}
        )


#: The multi-hunk task from the write-semantics evaluation: three edits to one
#: file, emitted in one round.
CALC = '''"""Small calculator with tax helpers."""

TAX_RATE = 0.10

__all__ = ["add", "subtotal", "total"]


def add(a, b):
    return a + b


def sub(a, b):
    return a - b


def subtotal(items):
    return sum(items)


def avg(items):
    if not items:
        return 0
    return sum(items) / len(items)


def total(items):
    return round(subtotal(items) * (1 + TAX_RATE), 2)
'''

CALC_EDITS = (
    ("TAX_RATE = 0.10", "TAX_RATE = 0.12"),
    (
        '__all__ = ["add", "subtotal", "total"]',
        '__all__ = ["add", "subtotal", "total", "multiply"]',
    ),
    (
        "def add(a, b):\n    return a + b\n\n\ndef sub",
        "def add(a, b):\n    return a + b\n\n\ndef multiply(a, b):\n    return a * b\n\n\ndef sub",
    ),
)


async def test_three_edits_to_one_file_in_one_round_all_land(tmp_path, monkeypatch):
    """The loop runs a round's calls as task-group children. Three edits to one
    file each read before any of them writes, so without the per-path lock
    each writes its own copy of the file and the last one wins: a lost update
    every result calls a success (30 of 30 runs in the evaluation). A slowed
    write keeps that window open, so the loss is deterministic when unguarded;
    under the lock the calls apply one at a time, and every edit is in the
    file."""
    monkeypatch.chdir(tmp_path)
    real_write = Path.write_text

    def slow_write(self: Path, data: str, **kwargs) -> int:
        time.sleep(0.05)
        return real_write(self, data, **kwargs)

    monkeypatch.setattr(Path, "write_text", slow_write)
    (tmp_path / "calc.py").write_text(CALC)
    edits = [
        (builtin.EditFile(), {"path": "calc.py", "old_string": old, "new_string": new})
        for old, new in CALC_EDITS
    ]

    results = await one_round(*edits)

    assert sorted(result.split("\n", 1)[0] for result in results) == [
        "edited calc.py (1 -> 1 lines)",
        "edited calc.py (1 -> 1 lines)",
        "edited calc.py (5 -> 9 lines)",
    ]
    landed = (tmp_path / "calc.py").read_text()
    for old, new in CALC_EDITS:
        assert new in landed and old not in landed, "every edit landed and none was lost"
    namespace: dict = {}
    exec(compile(landed, "calc.py", "exec"), namespace)
    assert namespace["total"]([100]) == 112.0 and namespace["multiply"](3, 4) == 12


async def test_a_round_of_writes_to_two_files_does_not_wait_on_each_other(tmp_path, monkeypatch):
    """The lock is per path: calls on different files in one round are as
    concurrent as before, and both land."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.txt").write_text("a\n")
    (tmp_path / "b.txt").write_text("b\n")
    read_a = await builtin.ReadFile().run({"path": "a.txt"})
    read_b = await builtin.ReadFile().run({"path": "b.txt"})

    results = await one_round(
        (builtin.WriteFile(), {"path": "a.txt", "content": "A\n", "expected_digest": digest_of(read_a)}),
        (builtin.WriteFile(), {"path": "b.txt", "content": "B\n", "expected_digest": digest_of(read_b)}),
        (builtin.WriteFile(), {"path": "c.txt", "content": "C\n"}),
    )

    landed_c = native("C\n")
    assert sorted(result.split("\n", 1)[0] for result in results) == [
        f"created c.txt (1 lines, {len(landed_c.encode())} bytes)",
        "overwrote a.txt (1 lines, 2 bytes)",
        "overwrote b.txt (1 lines, 2 bytes)",
    ]
    assert (tmp_path / "a.txt").read_text() == "A\n"
    assert (tmp_path / "b.txt").read_text() == "B\n"


async def test_a_symlink_shares_its_targets_lock(tmp_path, monkeypatch):
    """The lock is keyed by the resolved path, so two names for one file
    serialize like one: three edits through three names all land."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "real.txt").write_text("a\nb\nc\n")
    (tmp_path / "sub").mkdir()
    symlink_or_skip(tmp_path / "link.txt", tmp_path / "real.txt")
    symlink_or_skip(tmp_path / "sub" / "again.txt", tmp_path / "real.txt")
    edits = [
        (builtin.EditFile(), {"path": name, "old_string": old, "new_string": new})
        for name, old, new in (
            ("real.txt", "a", "A"),
            ("link.txt", "b", "B"),
            ("sub/again.txt", "c", "C"),
        )
    ]

    results = await one_round(*edits)

    assert len(results) == 3, "every call landed"
    assert (tmp_path / "real.txt").read_text() == "A\nB\nC\n"


async def test_the_digest_footer_is_deterministic_and_content_addressed(tmp_path, monkeypatch):
    """The digest footer names what landed: the same content gives the same
    digest on every write, a different content a different one."""
    monkeypatch.chdir(tmp_path)
    first = await builtin.WriteFile().run({"path": "a.txt", "content": "same\n"})
    second = await builtin.WriteFile().run({"path": "b.txt", "content": "same\n"})
    other = await builtin.WriteFile().run({"path": "c.txt", "content": "other\n"})
    same, different = native("same\n"), native("other\n")
    assert first.split("\n")[-1] == second.split("\n")[-1] == footer(same)
    assert other.split("\n")[-1] == footer(different) != footer(same)


# --- replace_all ---------------------------------------------------------------


async def test_replace_all_moves_every_occurrence_and_counts_them(tmp_path, monkeypatch):
    """The uniqueness rule is the default; ``replace_all`` trades it for every
    occurrence, and the head line says how many moved."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("x\ny\nx\n")
    out = await builtin.EditFile().run(
        {"path": "f.txt", "old_string": "x", "new_string": "b", "replace_all": True}
    )
    assert out == (
        "edited f.txt (2 replaced; 1 -> 1 lines)\n"
        "--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,3 @@\n-x\n+b\n y\n-x\n+b\n"
        f"{footer('b\ny\nb\n')}"
    )
    assert (tmp_path / "f.txt").read_text() == "b\ny\nb\n"


async def test_replace_all_with_one_occurrence_still_counts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("one\n")
    out = await builtin.EditFile().run(
        {"path": "f.txt", "old_string": "one", "new_string": "two", "replace_all": True}
    )
    assert out.split("\n")[0] == "edited f.txt (1 replaced; 1 -> 1 lines)"


async def test_replace_all_without_a_match_is_still_a_miss(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("one\n")
    with pytest.raises(ValueError, match="old_string not found in"):
        await builtin.EditFile().run(
            {"path": "f.txt", "old_string": "zzz", "new_string": "two", "replace_all": True}
        )


async def test_without_replace_all_the_uniqueness_rule_stands(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("x\ny\nx\n")
    with pytest.raises(ValueError, match="matches 2 times"):
        await builtin.EditFile().run(
            {"path": "f.txt", "old_string": "x", "new_string": "b", "replace_all": False}
        )


@pytest.mark.parametrize("bad", ["true", "false", 1])
async def test_a_non_boolean_replace_all_is_refused(tmp_path, monkeypatch, bad):
    """A string ``"false"`` read as truthy would replace every occurrence on
    a call that meant the opposite, so only a boolean is taken."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("x\n")
    with pytest.raises(ValueError, match="replace_all must be a boolean"):
        await builtin.EditFile().run(
            {"path": "f.txt", "old_string": "x", "new_string": "b", "replace_all": bad}
        )
    assert (tmp_path / "f.txt").read_text() == "x\n"


# --- the after_write hook ------------------------------------------------------


def relay(seen: list[dict[str, Any]], answer: list[str | None]) -> builtin.AfterWrite:
    """A relay double: one implementation recording what it was handed."""

    def call(**facts: Any) -> list[str | None]:
        seen.append(facts)
        return answer

    return call


async def test_an_after_write_note_joins_the_result_after_the_digest(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = await builtin.WriteFile(notify=relay([], ["ruff: clean"])).run(
        {"path": "f.txt", "content": "x\n"}
    )
    x = native("x\n")
    assert out == f"created f.txt (1 lines, {len(x.encode())} bytes)\n{footer(x)}\nruff: clean"
    every = await builtin.WriteFile(notify=relay([], ["one", None, "two"])).run(
        {"path": "g.txt", "content": "x\n"}
    )
    assert every.endswith(f"{footer(x)}\none\ntwo"), "every note lands, None adds nothing"


async def test_a_raising_after_write_is_reported_and_the_write_stands(tmp_path, monkeypatch):
    """Fail-open: the hook cannot fail the write it observes. Its failure is
    the note the model reads, naming the exception."""

    def broken(**facts: Any) -> list[str | None]:
        raise RuntimeError("boom")

    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("a\n")
    out = await builtin.EditFile(notify=broken).run(
        {"path": "f.txt", "old_string": "a", "new_string": "b"}
    )
    assert out.endswith(f"{footer('b\n')}\n(after_write: RuntimeError: boom)")
    assert (tmp_path / "f.txt").read_text() == "b\n"


async def test_without_an_implementation_nothing_changes(tmp_path, monkeypatch):
    """No relay, a relay with no implementation and one answering ``None``
    all leave the result as the tool alone shapes it."""
    monkeypatch.chdir(tmp_path)
    for notify in (None, relay([], []), relay([], [None])):
        (tmp_path / "f.txt").unlink(missing_ok=True)
        written = await builtin.WriteFile(notify=notify).run({"path": "f.txt", "content": "a\n"})
        out = await builtin.EditFile(notify=notify).run(
            {"path": "f.txt", "old_string": "a", "new_string": "b"}
        )
        a, b = native("a\n"), native("b\n")
        assert written == f"created f.txt (1 lines, {len(a.encode())} bytes)\n{footer(a)}"
        assert out == (
            "edited f.txt (1 -> 1 lines)\n--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n-a\n+b\n"
            f"{footer(b)}"
        )


async def test_the_hook_sees_the_write_before_after_and_error(tmp_path, monkeypatch):
    """A created file has no before; an edit hands over both texts; a refused
    write runs the hook too, with the failure and no after -- and its note
    rides along on the error."""
    monkeypatch.chdir(tmp_path)
    seen: list[dict[str, Any]] = []
    write = builtin.WriteFile(notify=relay(seen, ["seen"]))
    edit = builtin.EditFile(notify=relay(seen, ["seen"]))

    await write.run({"path": "new.txt", "content": "x\n"})
    await edit.run({"path": "new.txt", "old_string": "x", "new_string": "y"})
    with pytest.raises(ValueError) as failed:
        await write.run({"path": "new.txt", "content": "z\n"})

    path = tmp_path / "new.txt"
    assert [
        (f["tool"].name, f["path"], f["before"], f["after"], f["error"])
        for f in seen[:2]
    ] == [("write_file", path, None, "x\n", None), ("edit_file", path, "x\n", "y\n", None)]
    refused = seen[2]
    assert (refused["tool"].name, refused["path"], refused["before"], refused["after"]) == (
        "write_file",
        path,
        "y\n",
        None,
    )
    assert isinstance(refused["error"], ValueError)
    assert str(refused["error"]).startswith("overwriting new.txt needs expected_digest")
    assert str(failed.value).endswith("\nseen"), "the note rides along on the error"
    assert (tmp_path / "new.txt").read_text() == "y\n"


async def test_the_assembly_hands_the_write_tools_the_after_write_relay(tmp_path, monkeypatch):
    """``CodingTools.setup`` declares the spec; a consumer registers its
    implementation beside the built-in tools, and the assembled write tools
    carry the relay -- so a plugin's note reaches the model through the real
    pluggy wiring."""
    from coco.api import WriteSpec
    from coco.api.hooks import hookimpl
    from coco.api.plugin import Plugin

    class Journal(Plugin):
        provides = ()

        async def setup(self, ctx):
            ctx.register_hookspecs(WriteSpec)
            ctx.register_hooks(self)

        @hookimpl
        def after_write(self, tool, path, before, after, error):
            assert error is None
            return f"journal: {path.name} now {len(after.splitlines())} lines"

    monkeypatch.chdir(tmp_path)
    plan = plan_of(builtin.CodingTools, Journal)

    async with assembly(plan) as (ctx, asm):
        await asm.setup_all()
        tools = {tool.name: tool for contributed in ctx.hook.tools(session=SESSION, spec=SPEC) for tool in contributed}
        out = await tools["write_file"].run({"path": "f.txt", "content": "a\nb\n"})
        edit = await tools["edit_file"].run(
            {"path": "f.txt", "old_string": "b", "new_string": "c"}
        )

    created, edited = native("a\nb\n"), native("a\nc\n")
    assert out == (
        f"created f.txt (2 lines, {len(created.encode())} bytes)\n{footer(created)}\njournal: f.txt now 2 lines"
    )
    assert edit.endswith(f"{footer(edited)}\njournal: f.txt now 2 lines")


# --- scripted scenarios: a code file and a document ----------------------------


async def test_a_code_file_is_read_edited_in_one_round_and_renamed_throughout(tmp_path, monkeypatch):
    """The coding scenario end to end: the read prints the digest; three
    edits go out in one round and land under the lock, each result showing
    the lines it moved and the digest of the state it produced; a rename
    through ``replace_all`` follows alone, its diff and digest exact; the
    file still runs."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "calc.py").write_text(CALC)
    read = await builtin.ReadFile().run({"path": "calc.py"})
    assert read == f"{CALC}{footer(CALC)}", "the read ends with the digest"

    results = await one_round(
        *[
            (builtin.EditFile(), {"path": "calc.py", "old_string": old, "new_string": new})
            for old, new in CALC_EDITS
        ]
    )
    assert sorted(r.split("\n")[0] for r in results) == [
        "edited calc.py (1 -> 1 lines)",
        "edited calc.py (1 -> 1 lines)",
        "edited calc.py (5 -> 9 lines)",
    ]

    def moved(result: str) -> list[str]:
        """The diff's changed lines, without its two header lines."""
        return [line for line in result.split("\n")[2:] if line[:1] in "-+" and line[:3] not in ("---", "+++")]

    assert sorted(map(moved, results)) == sorted(
        [
            ["-TAX_RATE = 0.10", "+TAX_RATE = 0.12"],
            [
                '-__all__ = ["add", "subtotal", "total"]',
                '+__all__ = ["add", "subtotal", "total", "multiply"]',
            ],
            ["+", "+", "+def multiply(a, b):", "+    return a * b"],
        ]
    )
    digests = {r.split("\n")[-1].split(" ")[0] for r in results}
    landed = (tmp_path / "calc.py").read_text()
    assert len(digests) == 3, "each edit produced its own state"
    assert f"(sha256:{hashlib.sha256(landed.encode()).hexdigest()[:16]}," in digests, "the last one is on disk"
    assert landed == CALC.replace(*CALC_EDITS[0]).replace(*CALC_EDITS[1]).replace(*CALC_EDITS[2])

    renamed = await builtin.EditFile().run(
        {"path": "calc.py", "old_string": "items", "new_string": "prices", "replace_all": True}
    )
    final = landed.replace("items", "prices")
    removed = [line for line in moved(renamed) if line[0] == "-"]
    added = [line for line in moved(renamed) if line[0] == "+"]
    assert renamed.split("\n")[0] == "edited calc.py (8 replaced; 1 -> 1 lines)"
    assert [line[1:].replace("items", "prices") for line in removed] == [line[1:] for line in added]
    assert len(added) == 7, "eight occurrences over seven lines: the count is of occurrences"
    assert renamed.endswith(footer(final))
    assert (tmp_path / "calc.py").read_text() == final

    namespace: dict = {}
    exec(compile(final, "calc.py", "exec"), namespace)
    assert namespace["TAX_RATE"] == 0.12
    assert namespace["multiply"](3, 4) == 12
    assert namespace["total"]([100]) == 112.0
    assert namespace["avg"]([2, 4]) == 3.0


DEPLOY = """# Deployment Guide

The service ships as a container image and is started by the platform.

## Steps

- Build the image
- Push it to the registry
- Restart the deployment
"""

DEPLOY_HEADING = DEPLOY.replace("# Deployment Guide", "# Rolling Out the Service")
DEPLOY_PARAGRAPH = DEPLOY_HEADING.replace(
    "The service ships as a container image and is started by the platform.",
    "The service ships as a container image; the platform starts it and keeps it running.",
)
DEPLOY_LIST = DEPLOY_PARAGRAPH.replace(
    "- Restart the deployment",
    "- Restart the deployment\n- Watch the logs until the first health check passes",
)


async def test_a_document_is_edited_hunk_by_hunk_with_each_diff_checked(tmp_path, monkeypatch):
    """The doc-editing scenario: a heading change, a paragraph rewrite and a
    list append, one after the other on a markdown file. Each result's diff
    is the exact hunk with one line of context, and its digest is the digest
    of the content the next edit starts from."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "DEPLOY.md").write_text(DEPLOY)
    edit = builtin.EditFile()

    heading = await edit.run(
        {"path": "DEPLOY.md", "old_string": "# Deployment Guide", "new_string": "# Rolling Out the Service"}
    )
    paragraph = await edit.run(
        {
            "path": "DEPLOY.md",
            "old_string": "The service ships as a container image and is started by the platform.",
            "new_string": "The service ships as a container image; the platform starts it and keeps it running.",
        }
    )
    listing = await edit.run(
        {
            "path": "DEPLOY.md",
            "old_string": "- Restart the deployment",
            "new_string": "- Restart the deployment\n- Watch the logs until the first health check passes",
        }
    )

    assert heading == (
        "edited DEPLOY.md (1 -> 1 lines)\n--- a/DEPLOY.md\n+++ b/DEPLOY.md\n"
        "@@ -1,2 +1,2 @@\n-# Deployment Guide\n+# Rolling Out the Service\n \n"
        f"{footer(DEPLOY_HEADING)}"
    )
    assert paragraph == (
        "edited DEPLOY.md (1 -> 1 lines)\n--- a/DEPLOY.md\n+++ b/DEPLOY.md\n"
        "@@ -2,3 +2,3 @@\n \n-The service ships as a container image and is started by the platform.\n"
        "+The service ships as a container image; the platform starts it and keeps it running.\n \n"
        f"{footer(DEPLOY_PARAGRAPH)}"
    )
    assert listing == (
        "edited DEPLOY.md (1 -> 2 lines)\n--- a/DEPLOY.md\n+++ b/DEPLOY.md\n"
        "@@ -9 +9,2 @@\n - Restart the deployment\n+- Watch the logs until the first health check passes\n"
        f"{footer(DEPLOY_LIST)}"
    )
    assert (tmp_path / "DEPLOY.md").read_text() == DEPLOY_LIST
    reread = await builtin.ReadFile().run({"path": "DEPLOY.md"})
    assert reread == f"{DEPLOY_LIST}{footer(DEPLOY_LIST)}", "a read agrees with the last digest"


async def test_a_repeat_read_of_an_unchanged_file_returns_a_digest(tmp_path, monkeypatch):
    """The model already holds the text: a repeat read answers with the digest
    line, and force=true is the way back to the bytes."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("alpha\nbeta\n")
    tool = builtin.ReadFile()

    assert await tool.run({"path": "f.txt"}) == f"alpha\nbeta\n{footer('alpha\nbeta\n')}"
    repeat = await tool.run({"path": "f.txt"})

    assert repeat.startswith(
        "(unchanged since your earlier read of f.txt: 2 lines, 11 bytes, sha256:"
    )
    assert "force=true" in repeat


async def test_a_repeat_read_after_a_fold_returns_the_text_again(
    tmp_path, monkeypatch
):
    """A fold replaces the ledger and drops the earlier read from context,
    so the repeat-read memory must not short-circuit it: the first re-read
    after the fold returns the text, the read after that answers with the
    digest again."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("alpha\nbeta\n")
    session = Session(id="s")
    tool = builtin.ReadFile(session=session)

    first = await tool.run({"path": "f.txt"})
    assert first == f"alpha\nbeta\n{footer('alpha\nbeta\n')}"

    session.apply_fold([])  # a fold that dropped the read result

    after = await tool.run({"path": "f.txt"})
    assert after == first, "a post-fold re-read returns the text, not the stub"
    repeat = await tool.run({"path": "f.txt"})
    assert repeat.startswith(
        "(unchanged since your earlier read of f.txt: 2 lines, 11 bytes, sha256:"
    )


async def test_a_repeat_read_reports_the_same_digest(tmp_path, monkeypatch):
    """An unchanged file's repeat read answers with the digest line, and its
    value is the one the full read printed -- the token stays stable, so a
    write may use either read."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("alpha\nbeta\n")
    tool = builtin.ReadFile()

    first = await tool.run({"path": "f.txt"})
    repeat = await tool.run({"path": "f.txt"})

    assert digest_of(first) in repeat
    assert digest_of(first) == "sha256:" + hashlib.sha256(b"alpha\nbeta\n").hexdigest()[:16]


async def test_a_forced_or_changed_repeat_read_returns_the_text(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("alpha\n")
    tool = builtin.ReadFile()
    await tool.run({"path": "f.txt"})

    assert await tool.run({"path": "f.txt", "force": True}) == f"alpha\n{footer('alpha\n')}"

    (tmp_path / "f.txt").write_text("gamma\n")
    assert await tool.run({"path": "f.txt"}) == f"gamma\n{footer('gamma\n')}"


async def test_a_paged_read_is_never_short_circuited(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("1\n2\n3\n")
    tool = builtin.ReadFile()
    await tool.run({"path": "f.txt"})

    assert await tool.run({"path": "f.txt", "offset": 2, "limit": 1}) == "2"


async def test_a_second_reader_instance_reads_the_full_text(tmp_path):
    """The repeat-read memory belongs to the instance: another session's
    ``ReadFile`` for the same root still receives the text and digest footer
    on its first read."""
    (tmp_path / "notes.md").write_text("line one\nline two\n")
    first, second = builtin.ReadFile(root=tmp_path), builtin.ReadFile(root=tmp_path)

    text = "line one\nline two\n"
    assert await first.run({"path": "notes.md"}) == f"{text}{footer(text)}"
    assert await second.run({"path": "notes.md"}) == f"{text}{footer(text)}"


async def test_repeat_reads_share_an_entry_across_path_spellings_within_an_instance(
    tmp_path,
):
    """The key is the resolved path, so another spelling or a symlink of the
    same file is a repeat read within one instance, not a fresh one."""
    (tmp_path / "notes.md").write_text("alpha\nbeta\n")
    (tmp_path / "sub").mkdir()
    symlink_or_skip(tmp_path / "link.md", tmp_path / "notes.md")
    tool = builtin.ReadFile(root=tmp_path)

    first = await tool.run({"path": "notes.md"})
    assert first == f"alpha\nbeta\n{footer('alpha\nbeta\n')}"

    spelled = await tool.run({"path": "sub/../notes.md"})
    assert spelled.startswith(
        "(unchanged since your earlier read of notes.md: 2 lines, 11 bytes, sha256:"
    )
    linked = await tool.run({"path": "link.md"})
    assert linked.startswith(
        "(unchanged since your earlier read of link.md: 2 lines, 11 bytes, sha256:"
    )
    absolute = await tool.run({"path": str(tmp_path / "notes.md")})
    assert absolute.startswith(
        "(unchanged since your earlier read of notes.md: 2 lines, 11 bytes, sha256:"
    )


async def test_coding_tools_guidance_only_names_tools_in_the_effective_toolset():
    """The built-in guidance emits one line per remaining tool, omitting the
    excluded tools' lines."""
    plugin = builtin.CodingTools()

    lines = plugin.tool_guidance(tools=frozenset({"read_file", "run_command"}))

    assert len(lines) == 2
    assert any("read_file" in line for line in lines)
    assert any("run_command" in line for line in lines)
    assert not any("write_file" in line or "edit_file" in line for line in lines)


async def test_the_assembly_serves_tool_views():
    """``CodingTools.setup`` declares the tool-view spec and registers the
    module's views beside the tools: the assembled relay answers with a
    failed row for a non-zero exit."""
    plan = plan_of(builtin.CodingTools)

    async with assembly(plan) as (ctx, asm):
        await asm.setup_all()
        (view,) = ctx.hook.tool_view(
            tool="run_command",
            arguments={"command": "pytest"},
            result="exit 1\nstdout:\nhi\n",
            duration=0.4,
        )

    assert view.failed is True
    assert view.meta == "exit 1"


def test_a_relative_redirect_is_never_exempt_because_cwd_is_temp(tmp_path, monkeypatch):
    """The platform temp exemption applies to absolute targets only: a
    project placed under the temp directory still has its relative writes
    intercepted with ``write_file`` named."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtin.tempfile, "gettempdir", lambda: str(tmp_path))
    verdict = builtin._command_policy("echo hi > out.txt")
    assert verdict is not None and verdict.action == "deny"
    assert "write_file" in verdict.reason
