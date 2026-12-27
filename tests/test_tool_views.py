"""The tool views: one per built-in and web tool, pinned against the result
shapes the tools themselves answer with.

The result strings here are the shapes tests/test_tools.py and
tests/test_web_fetch.py pin on the tools; the views only relabel them. A
result no branch can read still comes back as a view, and a tool the module
does not know declines to the front's generic rail.
"""

import pytest
from coco.tools.views import ToolDisplay, ToolDisplaySpec, ToolDisplays, WebViews

VIEWS = ToolDisplays()
WEB = WebViews()


def view(tool, arguments, result=None, duration=None) -> ToolDisplay:
    """The built-in view for a tool the module knows; ``None`` would be a
    broken dispatch, so it fails here rather than in an attribute read."""
    v = VIEWS.tool_view(tool=tool, arguments=arguments, result=result, duration=duration)
    assert v is not None
    return v


def web(tool, arguments, result=None, duration=None) -> ToolDisplay:
    v = WEB.tool_view(tool=tool, arguments=arguments, result=result, duration=duration)
    assert v is not None
    return v


@pytest.mark.parametrize(
    ("tool", "arguments", "headline", "views"),
    [
        ("read_file", {"path": "notes.txt"}, "notes.txt", VIEWS),
        ("write_file", {"path": "f.txt", "content": "x"}, "f.txt", VIEWS),
        ("edit_file", {"path": "f.txt", "old_string": "a", "new_string": "b"}, "f.txt", VIEWS),
        ("run_command", {"command": "pytest  -q"}, "pytest -q", VIEWS),
        ("task", {"action": "logs", "id": "abc", "lines": 50}, "logs abc · 50 lines", VIEWS),
        ("glob", {"pattern": "*.py"}, "*.py", VIEWS),
        ("grep", {"pattern": "alpha"}, "alpha", VIEWS),
        ("web_fetch", {"url": "https://example.com/a"}, "example.com/a", WEB),
        ("web_search", {"query": "x"}, "x", WEB),
    ],
)
def test_every_tool_sketches_a_running_row(tool, arguments, headline, views):
    v = views.tool_view(tool=tool, arguments=arguments, result=None, duration=None)
    assert (v.headline, v.meta, v.body, v.failed, v.duration) == (
        headline,
        "",
        None,
        False,
        None,
    )


def test_read_file_headlines_carry_the_mode():
    assert view("read_file", {"path": "notes.txt"}).headline == "notes.txt"
    assert (
        view("read_file", {"path": "notes.txt", "pattern": "^alpha"}).headline
        == "notes.txt ~^alpha"
    )
    assert view("read_file", {"path": "src", "glob": "*.py"}).headline == "src/*.py"
    assert view("read_file", {"path": "f.txt", "offset": 2, "limit": 2}).headline == "f.txt:2-3"
    assert view("read_file", {"path": "f.txt", "offset": 2}).headline == "f.txt:2"


def test_read_file_done_view_folds_the_text():
    v = view("read_file", {"path": "notes.txt"}, "alpha\nbeta")
    assert (v.meta, v.body, v.failed, v.duration) == ("", "alpha\nbeta", False, None)


def test_read_file_digest_lands_on_the_status():
    digest = (
        "(unchanged since your earlier read of f.txt: 2 lines, 11 bytes, "
        "sha256:ab; pass force=true to read it again)"
    )
    v = view("read_file", {"path": "f.txt"}, digest)
    assert v.meta == "unchanged · 2 lines · 11 bytes"
    assert v.body is None


def test_read_file_footer_lands_on_the_status_and_leaves_the_body():
    """A full read ends with the digest footer: the fold keeps the text, the
    status carries the footer's facts in its own words."""
    v = view(
        "read_file",
        {"path": "notes.txt"},
        "alpha\nbeta\n(sha256:e49c81e2d2f84e25, 2 lines, 11 bytes)",
    )
    assert (v.meta, v.body, v.detail) == (
        "2 lines · 11 bytes · sha256:e49c81e2d2f84e25",
        "alpha\nbeta",
        "",
    )
    empty = view("read_file", {"path": "e.txt"}, "(sha256:e3b0c44298fc1c14, 0 lines, 0 bytes)")
    assert (empty.meta, empty.body) == ("0 lines · 0 bytes · sha256:e3b0c44298fc1c14", "")


def test_read_file_clip_note_lands_on_the_detail():
    clipped = "1\n2\n3\n… (clipped at 3 lines / 262144 bytes)"
    v = view("read_file", {"path": "big.txt"}, clipped)
    assert v.body == clipped
    assert v.detail == "4 lines · clipped"
    with_footer = view(
        "read_file", {"path": "big.txt"}, f"{clipped}\n(sha256:0123456789abcdef, 5 lines, 10 bytes)"
    )
    assert (with_footer.meta, with_footer.body, with_footer.detail) == (
        "5 lines · 10 bytes · sha256:0123456789abcdef",
        clipped,
        "4 lines · clipped",
    )


def test_read_file_no_matches_and_refusals():
    no_hits = view("read_file", {"path": "f"}, "(no matches)")
    assert (no_hits.meta, no_hits.body) == ("(no matches)", None)
    refused = view("read_file", {"path": "f"}, "(denied: read_file by rule cat:*)")
    assert (refused.failed, refused.meta, refused.body) == (
        True,
        "denied: read_file by rule cat:*",
        None,
    )
    errored = view("read_file", {"path": "nope.txt"}, "(error: [Errno 2] No such file)")
    assert (errored.failed, errored.meta) == (True, "error: [Errno 2] No such file")


def test_write_file_status_drops_the_path():
    v = view(
        "write_file",
        {"path": "deep/dir/file.txt", "content": "héllo\nworld\n"},
        "created deep/dir/file.txt (2 lines, 13 bytes)",
    )
    assert (v.headline, v.meta, v.body, v.failed) == (
        "deep/dir/file.txt",
        "created (2 lines, 13 bytes)",
        None,
        False,
    )
    overwrote = view(
        "write_file", {"path": "f.txt", "content": "new\n"}, "overwrote f.txt (1 lines, 4 bytes)"
    )
    assert overwrote.meta == "overwrote (1 lines, 4 bytes)"


def test_edit_file_folds_a_unified_diff():
    v = view(
        "edit_file",
        {"path": "f.txt", "old_string": "one\ntwo", "new_string": "one\ntwo\nthree"},
        "edited f.txt (2 -> 3 lines)",
    )
    assert (v.headline, v.meta) == ("f.txt", "edited (2 -> 3 lines)")
    assert v.body == "--- a/f.txt\n+++ b/f.txt\n@@ -1,2 +1,3 @@\n one\n two\n+three"


WRITE_RESULT = (
    "overwrote f.txt (1 lines, 4 bytes)\n"
    "--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n-old\n+new\n"
    "(sha256:3b28c908b4a8f1d2, 1 lines, 4 bytes)"
)
EDIT_RESULT = (
    "edited f.txt (1 -> 1 lines)\n"
    "--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n-alpha beta\n+alpha BETA\n"
    "(sha256:9d6c7f3e2a1b4c5d, 1 lines, 11 bytes)"
)


def test_a_write_result_folds_its_diff_and_puts_the_digest_on_the_status():
    """The result the tools answer with now: the head line names the action
    and the size, the diff is the fold body, the digest footer moves to the
    status after the head's facts."""
    v = view("write_file", {"path": "f.txt", "content": "new\n"}, WRITE_RESULT)
    assert (v.headline, v.meta, v.body, v.failed) == (
        "f.txt",
        "overwrote (1 lines, 4 bytes) · sha256:3b28c908b4a8f1d2",
        "--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n-old\n+new",
        False,
    )
    created = view(
        "write_file",
        {"path": "f.txt", "content": "x\n"},
        f"created f.txt (1 lines, 2 bytes)\n(sha256:3b28c908b4a8f1d2, 1 lines, 2 bytes)",
    )
    assert (created.meta, created.body) == (
        "created (1 lines, 2 bytes) · sha256:3b28c908b4a8f1d2",
        None,
    ), "a created file carries no diff, so the raw result folds"


def test_an_edit_result_folds_the_diff_it_carries():
    v = view("edit_file", {"path": "f.txt", "old_string": "beta", "new_string": "BETA"}, EDIT_RESULT)
    assert (v.meta, v.body) == (
        "edited (1 -> 1 lines) · sha256:9d6c7f3e2a1b4c5d",
        "--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n-alpha beta\n+alpha BETA",
    )
    replaced = view(
        "edit_file",
        {"path": "f.txt", "old_string": "x", "new_string": "b", "replace_all": True},
        "edited f.txt (2 replaced; 1 -> 1 lines)\n--- a/f.txt\n+++ b/f.txt\n"
        "@@ -1,3 +1,3 @@\n-x\n+b\n y\n-x\n+b\n(sha256:0f1e2d3c4b5a6978, 3 lines, 6 bytes)",
    )
    assert (replaced.meta, replaced.body) == (
        "edited (2 replaced · 1 -> 1 lines) · sha256:0f1e2d3c4b5a6978",
        "--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,3 @@\n-x\n+b\n y\n-x\n+b",
    )


def test_an_after_write_note_stays_in_the_fold():
    """A note a write hook appended after the digest footer is the model's to
    read, so it stays with the body; the footer before it still lands on the
    status."""
    noted = view(
        "write_file",
        {"path": "f.txt", "content": "new\n"},
        f"{WRITE_RESULT}\nruff: clean",
    )
    assert (noted.meta, noted.body) == (
        "overwrote (1 lines, 4 bytes) · sha256:3b28c908b4a8f1d2",
        "--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n-old\n+new\nruff: clean",
    )


def test_edit_file_miss_is_a_failed_view():
    miss = "(error: old_string not found in f.txt; the closest line is 2: 'def delta():')"
    v = view("edit_file", {"path": "f.txt", "old_string": "x", "new_string": "y"}, miss)
    assert (v.failed, v.meta) == (
        True,
        "error: old_string not found in f.txt; the closest line is 2: 'def delta():'",
    )
    ambiguous = "(error: old_string matches 2 times in f.txt (lines 1, 3); edit needs a unique match)"
    v = view("edit_file", {"path": "f.txt", "old_string": "x", "new_string": "y"}, ambiguous)
    assert (v.failed, v.meta) == (
        True,
        "error: old_string matches 2 times in f.txt (lines 1, 3); edit needs a unique match",
    )


def test_glob_counts_and_strips_the_cap_note():
    v = view("glob", {"pattern": "**/*.txt"}, "a.txt\nsub/b.txt")
    assert (v.headline, v.meta, v.body) == ("**/*.txt", "2 files", "a.txt\nsub/b.txt")
    capped = view("glob", {"pattern": "**/*.txt"}, "a.txt\n(stopped at 1 entries)")
    assert (capped.meta, capped.body) == ("1+ files", "a.txt")
    assert view("glob", {"pattern": "*.md"}, "(no matches)").meta == "no matches"
    refused = view("glob", {"pattern": "*"}, "(denied: glob by rule x)")
    assert refused.failed is True


def test_grep_counts_hits_files_and_skips():
    hits = "notes.txt:1: alpha one\nnotes.txt:3: alpha three"
    v = view("grep", {"pattern": "alpha"}, hits)
    assert (v.headline, v.meta, v.body) == ("alpha", "2 hits · 1 files", hits)
    assert v.detail == "", "the counts live on the rail; the fold keeps the line count"
    scoped = view("grep", {"pattern": "alpha", "path": "src"}, "src/a.py:1: alpha")
    assert scoped.headline == "alpha ~src"
    assert scoped.meta == "1 hits · 1 files"


def test_grep_cap_and_skip_notes_move_to_the_status():
    capped = view("grep", {"pattern": "x"}, "a.txt:1: x\na.txt:2: x\n(stopped at 2 hits)")
    assert capped.meta == "2+ hits · 1 files"
    assert capped.body == "a.txt:1: x\na.txt:2: x"
    skipped = view("grep", {"pattern": "x"}, "small.txt:1: alpha\n(skipped 1 oversized file)")
    assert skipped.meta == "1 hits · 1 files · skipped 1 oversized"
    assert view("grep", {"pattern": "zebra"}, "(no matches)").meta == "no hits"


def test_run_command_running_view_collapses_the_command():
    v = view("run_command", {"command": "pytest   -q\n  tests"})
    assert (v.headline, v.meta, v.failed, v.body) == ("pytest -q tests", "", False, None)


def test_run_command_exit_zero_puts_the_sections_in_the_body():
    v = view("run_command", {"command": "echo coco-tools"}, "exit 0\nstdout:\ncoco-tools\n", 0.4)
    assert (v.meta, v.failed, v.body, v.duration) == (
        "exit 0",
        False,
        "stdout:\ncoco-tools",
        0.4,
    )


def test_run_command_nonzero_exit_marks_the_row_failed():
    v = view("run_command", {"command": "false"}, "exit 1", 0.1)
    assert (v.meta, v.failed, v.body) == ("exit 1", True, None)
    stderr = view("run_command", {"command": "x"}, "exit 1\nstderr:\nerr\n", 0.1)
    assert (stderr.failed, stderr.body) == (True, "stderr:\nerr")


def test_run_command_served_background_and_timeout():
    served = view(
        "run_command", {"command": "cat notes.txt"}, "[served by read_file]\nalpha\nbeta", 0.1
    )
    assert (served.meta, served.body) == ("→ read_file", "alpha\nbeta")
    chained = view(
        "run_command",
        {"command": "cat a.txt && ls"},
        "[served by read_file, glob — segments: cat a.txt → read_file; ls → glob]\n\na.txt",
        0.1,
    )
    assert (chained.meta, chained.body) == ("→ read_file, glob", "\na.txt")
    fetched = view(
        "run_command",
        {"command": "curl -s https://example.com/"},
        "[served by web_fetch — run_command does not fetch URLs]\n<title>t</title>",
        0.1,
    )
    assert (fetched.meta, fetched.body) == ("→ web_fetch", "<title>t</title>")
    background = view("run_command", {"command": "sleep 30"}, "task abc123 (pid 4242): running", 0.1)
    assert (background.meta, background.body) == ("task abc123 (pid 4242): running", None)
    timed = view(
        "run_command",
        {"command": "x"},
        "exit -9\nstdout:\npartial-out\n\n"
        "(timed out after 0.2s; partial output above; "
        "re-run with background=true for longer work)",
        0.2,
    )
    assert (timed.meta, timed.failed, timed.body) == ("timed out after 0.2s", True, "stdout:\npartial-out")


def test_run_command_cap_notice_stays_in_the_body():
    notice = (
        "(timeout capped at 180s of the requested 300s; "
        "use background=true for longer runs)"
    )
    v = view("run_command", {"command": "true", "timeout": 300}, f"{notice}\nexit 0", 0.1)
    assert (v.meta, v.failed, v.body) == ("exit 0", False, notice)


def test_run_command_refusals_take_the_shared_branch():
    v = view("run_command", {"command": "echo hi > f"}, "(denied: run_command by rule echo:*)")
    assert (v.failed, v.meta, v.body) == (True, "denied: run_command by rule echo:*", None)


def test_auto_review_refusals_take_the_shared_failed_branch():
    denied = view(
        "write_file",
        {"path": "f.txt", "content": "hello"},
        "(auto-review denied: too dangerous)",
        0.1,
    )
    assert (denied.headline, denied.failed, denied.meta, denied.body) == (
        "f.txt",
        True,
        "auto-review denied: too dangerous",
        None,
    )
    escalated = view(
        "read_file",
        {"path": "f.txt"},
        "(auto-review escalated: write_thing needs approval and no UI is attached)",
    )
    assert (escalated.failed, escalated.meta) == (
        True,
        "auto-review escalated: write_thing needs approval and no UI is attached",
    )
    unavailable = view("run_command", {"command": "ls"}, "(auto-review unavailable: boom)")
    assert (unavailable.failed, unavailable.meta) == (True, "auto-review unavailable: boom")


def test_run_command_views_name_the_directory_the_command_ran_in():
    """Every result carries ``(in <path>)`` on its head line: the view keeps
    the exit code on the rail and opens the fold with the directory -- a
    served call, a background start, a timeout and a capped notice alike."""
    ran = view("run_command", {"command": "pwd"}, "exit 0 (in /tmp/work)\nstdout:\n/tmp/work\n", 0.1)
    assert (ran.meta, ran.failed, ran.body) == ("exit 0", False, "(in /tmp/work)\nstdout:\n/tmp/work")
    served = view(
        "run_command", {"command": "cat f"}, "[served by read_file] (in /tmp/work)\nalpha", 0.1
    )
    assert (served.meta, served.body) == ("→ read_file", "(in /tmp/work)\nalpha")
    background = view(
        "run_command", {"command": "sleep 30"}, "task abc123 (pid 4242): running (in /tmp/work)", 0.1
    )
    assert (background.meta, background.body) == (
        "task abc123 (pid 4242): running",
        "(in /tmp/work)",
    )
    timed = view(
        "run_command",
        {"command": "x"},
        "exit -9 (in /tmp/work)\nstdout:\npartial-out\n\n"
        "(timed out after 0.2s; partial output above; "
        "re-run with background=true for longer work)",
        0.2,
    )
    assert (timed.meta, timed.failed, timed.body) == (
        "timed out after 0.2s",
        True,
        "(in /tmp/work)\nstdout:\npartial-out",
    )
    notice = "(timeout capped at 180s of the requested 300s; use background=true for longer runs)"
    capped = view("run_command", {"command": "true", "timeout": 300}, f"{notice}\nexit 0 (in /tmp/work)", 0.1)
    assert (capped.meta, capped.body) == ("exit 0", f"(in /tmp/work)\n{notice}")


def test_task_status_and_stop_views():
    running = view("task", {"action": "status", "id": "abc123"}, "task abc123: running (pid 4242, 12s)")
    assert (running.headline, running.meta) == ("status abc123", "running · 12s")
    exited = view("task", {"action": "status", "id": "abc123"}, "task abc123: exited 0 after 5s")
    assert exited.meta == "exited 0 · 5s"
    stopped = view("task", {"action": "stop", "id": "abc123"}, "task abc123: stopped (exit -9)")
    assert (stopped.headline, stopped.meta) == ("stop abc123", "stopped (exit -9)")


def test_task_list_and_logs_fold_their_text():
    listing = view("task", {"action": "list"}, "task a: running (0s) cmd\ntask b: exited 0 (5s) cmd")
    assert (listing.headline, listing.meta, listing.body) == (
        "list",
        "2 tasks",
        "task a: running (0s) cmd\ntask b: exited 0 (5s) cmd",
    )
    assert view("task", {"action": "list"}, "(no tasks)").meta == "no tasks"
    logs = view("task", {"action": "logs", "id": "abc", "lines": 50}, "(no output yet)")
    assert (logs.headline, logs.body) == ("logs abc · 50 lines", "(no output yet)")


def test_task_unknown_id_is_a_failed_view():
    v = view("task", {"action": "status", "id": "deadbeef"}, "(unknown task: deadbeef)")
    assert (v.failed, v.meta) == (True, "unknown task: deadbeef")


ARTICLE_MARKDOWN = (
    "# Heading One\n\nFirst paragraph with a [link](https://example.com).\n\n"
    "- alpha\n- beta\n"
)
PYTHON_BODY = "\n".join(f"def test_{i}(): ...  " + "x" * 60 for i in range(80))


def test_web_fetch_headlines_drop_the_scheme():
    assert web("web_fetch", {"url": "https://example.com/a"}).headline == "example.com/a"
    assert web("web_fetch", {"url": "http://example.com"}).headline == "example.com"


def test_web_fetch_statuses():
    pages = web("web_fetch", {"url": "https://example.com/a"}, ARTICLE_MARKDOWN, 0.8)
    assert pages.meta == f"{len(ARTICLE_MARKDOWN)} chars"
    assert pages.body == ARTICLE_MARKDOWN
    assert pages.duration == 0.8
    plain = web("web_fetch", {"url": "https://example.com/t.py"}, PYTHON_BODY, 0.2)
    assert plain.meta == "plain text"
    rendered = web(
        "web_fetch", {"url": "https://example.com/js", "render": True}, ARTICLE_MARKDOWN, 1.2
    )
    assert rendered.meta == f"{len(ARTICLE_MARKDOWN)} chars · rendered"


def test_web_fetch_fallback_names_the_retry_pointer():
    fallback = (
        "(web_fetch: no main content extracted from https://example.com/shell; "
        "the page may be JavaScript-rendered -- retry with render=true)\n\n"
        "<html><body><div id=root></div></body></html>"
    )
    v = web("web_fetch", {"url": "https://example.com/shell"}, fallback, 0.3)
    assert (v.meta, v.body) == ("no content · retry render=true", fallback)
    rendered = web(
        "web_fetch", {"url": "https://example.com/shell", "render": True}, fallback, 0.3
    )
    assert rendered.meta == "no content"


def test_web_fetch_errors_are_failed_views():
    http = web(
        "web_fetch", {"url": "https://example.com/x"}, "(error: https://example.com/x: HTTP 404)", 0.1
    )
    assert (http.failed, http.meta) == (True, "error: https://example.com/x: HTTP 404")
    extra = (
        "(error: web_fetch render=true needs the render extra: sync with "
        "'coco-tools[render]' and run 'playwright install chromium')"
    )
    v = web("web_fetch", {"url": "https://example.com/js", "render": True}, extra, 0.1)
    assert (v.failed, v.meta) == (True, extra[1:-1])


def test_web_search_views():
    results = "Alpha — https://a.example/\nBeta — https://b.example/"
    v = web("web_search", {"query": "x"}, results, 0.5)
    assert (v.headline, v.meta, v.body) == ("x", "2 results", results)
    assert v.failed is False
    assert web("web_search", {"query": "x"}, "(web_search: no results)").meta == "no results"


def test_the_clipped_arguments_fall_back_to_an_empty_headline():
    """A subscriber clips the arguments JSON; when it no longer parses the
    host passes ``{}``, and the view names no headline -- the front's own
    fallback renders the row. The result is still parsed."""
    for tool in ("read_file", "write_file", "edit_file", "run_command", "task", "glob", "grep"):
        v = view(tool, {}, "exit 0" if tool == "run_command" else "x")
        assert v.headline == ""
        assert v.failed is False


def test_file_tools_never_carry_a_duration():
    v = view("read_file", {"path": "f"}, "alpha", 2.0)
    assert v.duration is None


def test_unknown_tools_decline():
    assert VIEWS.tool_view(tool="mystery", arguments={"x": 1}, result="y", duration=None) is None
    assert WEB.tool_view(tool="read_file", arguments={"path": "f"}, result="x", duration=None) is None
    assert WEB.tool_view(tool="mystery", arguments={}, result="y", duration=None) is None


def test_tool_display_is_neutral_data_for_the_tool_call_projection():
    """Providers return plain display data; the agent layer consumes it by
    attribute into a ToolCall status without a shared presentation class."""
    from types import SimpleNamespace
    from typing import Any, cast

    from coco.agent.resources import AgentProjection

    display = ToolDisplay(
        headline="x",
        meta="read",
        detail="1 line",
        body="content",
        failed=False,
        duration=0.2,
        syntax="text",
    )

    class Hook:
        def tool_view(self, **kwargs):
            return [display]

    ctx = cast(Any, SimpleNamespace(hook=Hook()))
    projection = AgentProjection(ctx, "p")
    status = projection._tool_status_dict(
        ctx, "peek", {"path": "a.txt"}, "content", 0.2, "succeeded"
    )
    assert status["headline"] == "x"
    assert status["meta"] == "read"
    assert status["detail"] == "1 line"
    assert status["body"] == "content"
    assert status["failed"] is False
    assert status["duration"] == 0.2
    assert status["syntax"] == "text"


def test_tool_display_projects_body_and_syntax_without_content():
    from types import SimpleNamespace
    from typing import Any, cast

    from coco.agent.resources import AgentProjection
    display = ToolDisplay(headline="cmd", meta="exit 0", body="out", syntax="diff")

    class Hook:
        def tool_view(self, **kwargs):
            return [display]

    ctx = cast(Any, SimpleNamespace(hook=Hook()))
    projection = AgentProjection(ctx, "p")
    status = projection._tool_status_dict(
        ctx, "run_command", {"command": "cmd"}, "out", 0.4, "succeeded"
    )
    assert status["headline"] == "cmd"
    assert status["meta"] == "exit 0"
    assert status["body"] == "out"
    assert status["duration"] == 0.4


def test_hook_spec_relay_uses_neutral_display():
    """Registering ToolDisplaySpec still lets the assembly relay a provider's
    ToolDisplay through ctx.hook.tool_view."""
    import anyio
    from coco.api.config import AppConfig
    from coco.api.hooks import hookimpl
    from coco.api.plugin import Plugin
    from coco.core.resolve import solve
    from coco.tools.builtin import CodingTools
    from conftest import TEST_PROFILE, assembly, entry

    class Extra(Plugin):
        provides = ()

        async def setup(self, ctx):
            ctx.register_hookspecs(ToolDisplaySpec)
            ctx.register_hooks(self)

        @hookimpl
        def tool_view(self, tool, arguments, result, duration):
            if tool == "peek":
                return ToolDisplay(headline="peek", meta=result or "")
            return None

    found = {
        "tools": entry("tools", CodingTools),
        "extra": entry("extra", Extra),
    }
    plan = solve(list(found), found, AppConfig(), TEST_PROFILE)

    async def run() -> None:
        async with assembly(plan) as (ctx, asm):
            await asm.setup_all()
            (display,) = ctx.hook.tool_view(
                tool="peek", arguments={}, result="done", duration=None
            )
            assert isinstance(display, ToolDisplay)
            assert (display.headline, display.meta) == ("peek", "done")

    anyio.run(run)
