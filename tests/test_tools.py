"""The built-in coding tools: caps, clipping, and the registration chain.

Caps are module constants, so each cap test monkeypatches the constant and
pins the behavior it produces. The closing test pins the whole chain -- the
``tools`` entry point lands in the agent profile, sets up through the
extension point, and the aggregation yields the wire names.
"""

import pytest
from coco.core.config import load
from coco.core.plan import plan_for
from coco.tools import builtin

from conftest import assembly

pytestmark = pytest.mark.anyio


async def test_read_file_returns_the_file_text(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("alpha\nbeta\n")
    assert await builtin.ReadFile().run({"path": "notes.txt"}) == "alpha\nbeta"


async def test_read_file_clips_at_the_line_cap_and_appends_the_note(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtin, "_READ_LINES", 3)
    (tmp_path / "big.txt").write_text("1\n2\n3\n4\n5\n")
    out = await builtin.ReadFile().run({"path": "big.txt"})
    assert out.startswith("1\n2\n3\n")
    assert out.endswith("… (clipped at 3 lines / 262144 bytes)")


async def test_a_missing_read_raises_oserror(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(OSError):
        await builtin.ReadFile().run({"path": "nope.txt"})


async def test_write_file_creates_parents_and_reports_the_byte_count(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = await builtin.WriteFile().run({"path": "deep/dir/file.txt", "content": "héllo"})
    assert out == (
        f"wrote {tmp_path / 'deep' / 'dir' / 'file.txt'}"
        f" ({len('héllo'.encode())} bytes)"
    )
    assert (tmp_path / "deep" / "dir" / "file.txt").read_text() == "héllo"


async def test_edit_file_replaces_the_one_match(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("alpha beta")
    out = await builtin.EditFile().run(
        {"path": "f.txt", "old_string": "beta", "new_string": "BETA"}
    )
    assert out == f"edited {tmp_path / 'f.txt'}"
    assert (tmp_path / "f.txt").read_text() == "alpha BETA"


async def test_edit_file_without_a_match_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("alpha")
    with pytest.raises(ValueError, match="not found"):
        await builtin.EditFile().run(
            {"path": "f.txt", "old_string": "beta", "new_string": "x"}
        )


async def test_edit_file_with_ambiguous_matches_raises_naming_the_count(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("x x")
    with pytest.raises(ValueError, match="matches 2 times"):
        await builtin.EditFile().run(
            {"path": "f.txt", "old_string": "x", "new_string": "y"}
        )


async def test_run_command_reports_the_exit_and_stdout(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = await builtin.RunCommand().run({"command": "echo coco-tools"})
    assert out == "exit 0\nstdout:\ncoco-tools\n"


async def test_run_command_reports_a_nonzero_exit_as_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert await builtin.RunCommand().run({"command": "false"}) == "exit 1"


async def test_run_command_times_out_and_returns_the_note(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtin, "_COMMAND_TIMEOUT", 0.2)
    out = await builtin.RunCommand().run({"command": "sleep 2"})
    assert "timed out" in out


async def test_run_command_shows_stderr_only_when_present(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = await builtin.RunCommand().run({"command": "echo err 1>&2; false"})
    assert out == "exit 1\nstderr:\nerr\n"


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


async def test_the_agent_profile_aggregates_the_six_tools_through_the_hook(coco_home):
    """Entry point -> hookimpl -> aggregation: the ``tools`` plugin rides the
    agent profile, its hookimpl registers during setup, and the aggregated
    hook call yields the wire names."""
    plan = plan_for(load(), profile="agent")

    async with assembly(plan) as (ctx, asm):
        await asm.setup_all()
        names = sorted(t.name for ts in ctx.hook.tools() for t in ts)

    assert names == ["edit_file", "glob", "grep", "read_file", "run_command", "write_file"]

async def test_a_timed_out_command_takes_its_children_with_it(tmp_path, monkeypatch):
    """The timeout kills the command's process group, not just the shell:
    a pipeline's members must not survive as orphans."""
    import os

    import anyio

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtin, "_COMMAND_TIMEOUT", 0.5)
    pidfile = tmp_path / "child.pid"
    out = await builtin.RunCommand().run(
        {"command": f"sh -c 'sleep 30 & echo $! > {pidfile}; wait'"}
    )

    assert "timed out" in out
    await anyio.sleep(0.1)
    pid = int(pidfile.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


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
