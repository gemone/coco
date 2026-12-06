"""The built-in coding tools: caps, clipping, and the registration chain.

Caps are module constants, so each cap test monkeypatches the constant and
pins the behavior it produces. The closing test pins the whole chain -- the
``tools`` entry point lands in the agent profile, sets up through the
extension point, and the aggregation yields the wire names.
"""

import pytest
from coco.api.config import AppConfig
from coco.api.errors import ConfigError
from coco.core.config import load
from coco.core.plan import plan_for
from coco.tools import builtin

from conftest import assembly, plan_of, real_ctx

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


async def test_write_file_creates_parents_and_reports_lines_and_bytes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = await builtin.WriteFile().run({"path": "deep/dir/file.txt", "content": "héllo\nworld\n"})
    assert out == "created deep/dir/file.txt (2 lines, 13 bytes)"
    assert (tmp_path / "deep" / "dir" / "file.txt").read_text() == "héllo\nworld\n"


async def test_write_file_says_when_it_overwrote_an_existing_file(tmp_path, monkeypatch):
    """The rail's one line tells created from overwritten: a write that
    replaces a file is the case a reader most wants named."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("old\n")
    out = await builtin.WriteFile().run({"path": "f.txt", "content": "new\n"})
    assert out == "overwrote f.txt (1 lines, 4 bytes)"
    assert (tmp_path / "f.txt").read_text() == "new\n"


async def test_write_file_counts_an_empty_file_as_no_lines(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = await builtin.WriteFile().run({"path": "empty.txt", "content": ""})
    assert out == "created empty.txt (0 lines, 0 bytes)"
    assert (tmp_path / "empty.txt").read_text() == ""


async def test_edit_file_replaces_the_one_match(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("alpha beta")
    out = await builtin.EditFile().run(
        {"path": "f.txt", "old_string": "beta", "new_string": "BETA"}
    )
    assert out == "edited f.txt (1 -> 1 lines)"
    assert (tmp_path / "f.txt").read_text() == "alpha BETA"


async def test_edit_file_reports_a_multi_line_replacement(tmp_path, monkeypatch):
    """The line delta is what the rail's one line can say about the change."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("one\ntwo\n")
    out = await builtin.EditFile().run(
        {"path": "f.txt", "old_string": "one\ntwo", "new_string": "one\ntwo\nthree"}
    )
    assert out == "edited f.txt (2 -> 3 lines)"
    assert (tmp_path / "f.txt").read_text() == "one\ntwo\nthree\n"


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


async def test_a_background_command_ignores_the_foreground_cap(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = await builtin.RunCommand().run(
        {"command": "sleep 30", "timeout": 300, "background": True}
    )
    assert out.startswith("task ")
    assert out.endswith(": running")
    task_id = out.split()[1]

    stopped = await builtin.Task().run({"action": "stop", "id": task_id})
    assert stopped == f"task {task_id}: stopped (exit -9)"


async def test_coding_tools_reads_the_timeout_cap_from_its_config_section():
    """``CodingTools.setup`` reads ``timeout_cap`` from the plugin's own
    config section; the ``run_command`` it contributes then enforces it."""
    config = AppConfig(plugin_config={"CodingTools": {"timeout_cap": 5}})
    plan = plan_of(builtin.CodingTools, config=config)

    async with assembly(plan, config=config) as (ctx, asm):
        await asm.setup_all()
        tools = [tool for contributed in ctx.hook.tools() for tool in contributed]
        command = next(tool for tool in tools if tool.name == "run_command")
        out = await command.run({"command": "true", "timeout": 6})
        assert out.startswith("(timeout capped at 5s of the requested 6s")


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


async def test_the_agent_profile_aggregates_the_seven_tools_through_the_hook(coco_home):
    """Entry point -> hookimpl -> aggregation: the ``tools`` plugin rides the
    agent profile, its hookimpl registers during setup, and the aggregated
    hook call yields the wire names."""
    plan = plan_for(load(), profile="agent")

    async with assembly(plan) as (ctx, asm):
        await asm.setup_all()
        names = sorted(t.name for ts in ctx.hook.tools() for t in ts)

    assert names == [
        "edit_file",
        "glob",
        "grep",
        "read_file",
        "run_command",
        "task",
        "write_file",
    ]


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


async def test_a_background_command_reports_running_and_stops(tmp_path, monkeypatch):
    """``background=true`` hands the command to a task: status names it,
    logs carry its output, and stop kills its whole group."""
    import anyio

    monkeypatch.chdir(tmp_path)
    out = await builtin.RunCommand().run(
        {"command": "echo bg-up; sleep 30", "background": True}
    )
    assert out.startswith("task ")
    assert out.endswith(": running")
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
    assert stopped == f"task {task_id}: stopped (exit -9)"

    status = await task.run({"action": "status", "id": task_id})
    assert f"task {task_id}: exited -9 after " in status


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


async def test_teardown_kills_a_running_job_and_clears_the_registry(
    tmp_path, monkeypatch
):
    import os

    monkeypatch.chdir(tmp_path)
    out = await builtin.RunCommand().run({"command": "sleep 30", "background": True})
    task_id = out.split()[1]
    with builtin._jobs_lock:
        job = builtin._jobs[task_id]
    pid = job.proc.pid

    await builtin.CodingTools().teardown()

    assert job.proc.poll() is not None
    with builtin._jobs_lock:
        assert builtin._jobs == {}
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
        "cat a.txt | head",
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


def test_the_command_policy_declines_on_a_non_bash_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    """The steering policy is a bash tokenizer (shlex); with the platform
    speaking PowerShell it declines everything -- the loop's rules and the
    reviewer still apply there."""
    monkeypatch.setattr("coco.tools.builtin.shell_name", lambda: "powershell")
    assert builtin._command_policy("cat notes.txt") is None
    assert builtin._command_policy("cat << EOF > f.txt") is None


async def test_run_command_serves_through_the_named_tool(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("alpha\nbeta\n")
    tool = builtin.RunCommand(
        servants={"read_file": builtin.ReadFile()}, policy=builtin._command_policy
    )

    out = await tool.run({"command": "cat notes.txt"})

    assert out == "[served by read_file]\nalpha\nbeta", "the shell never ran"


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
        tools = [tool for contributed in ctx.hook.tools() for tool in contributed]
        command = next(tool for tool in tools if tool.name == "run_command")
        out = await command.run({"command": "cat notes.txt"})

    assert out == "[served by read_file]\nalpha"


async def test_intercept_commands_false_turns_the_policy_off(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = AppConfig(plugin_config={"CodingTools": {"intercept_commands": False}})
    plan = plan_of(builtin.CodingTools, config=config)

    async with assembly(plan, config=config) as (ctx, asm):
        await asm.setup_all()
        tools = [tool for contributed in ctx.hook.tools() for tool in contributed]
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
        tools = [tool for contributed in ctx.hook.tools() for tool in contributed]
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
    with pytest.raises(ValueError, match="offset must be a positive integer"):
        await builtin.ReadFile().run({"path": "notes.txt", "offset": 0})


async def test_read_file_names_the_glob_hint_for_a_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "src").mkdir()

    with pytest.raises(ValueError, match="pass glob="):
        await builtin.ReadFile().run({"path": "src"})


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


async def test_a_repeat_read_of_an_unchanged_file_returns_a_digest(tmp_path, monkeypatch):
    """The model already holds the text: a repeat read answers with the digest
    line, and force=true is the way back to the bytes."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("alpha\nbeta\n")
    tool = builtin.ReadFile()

    assert await tool.run({"path": "f.txt"}) == "alpha\nbeta"
    repeat = await tool.run({"path": "f.txt"})

    assert repeat.startswith(
        "(unchanged since your earlier read of f.txt: 2 lines, 11 bytes, sha256:"
    )
    assert "force=true" in repeat


async def test_a_forced_or_changed_repeat_read_returns_the_text(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("alpha\n")
    tool = builtin.ReadFile()
    await tool.run({"path": "f.txt"})

    assert await tool.run({"path": "f.txt", "force": True}) == "alpha"

    (tmp_path / "f.txt").write_text("gamma\n")
    assert await tool.run({"path": "f.txt"}) == "gamma"


async def test_a_paged_read_is_never_short_circuited(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.txt").write_text("1\n2\n3\n")
    tool = builtin.ReadFile()
    await tool.run({"path": "f.txt"})

    assert await tool.run({"path": "f.txt", "offset": 2, "limit": 1}) == "2"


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
