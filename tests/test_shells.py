"""The shell contract: platform choice, invocations, separator rows, and the
shell text vocabulary.

``shells.shell_name`` decides by platform; ``invocation`` names the process
the tool starts; ``SEPARATORS`` drives the loop's quote-aware splitter.
``blanked``/``shell_syntax``/``shell_text``/``segments`` are the one view the
command policy and the reviewer read. The tests pin all of it, plus the
PowerShell splitter behavior, since the rows are facts the loop and the tool
must agree on.
"""

import pytest
from coco.agent.loop import AgentLoop, _BUILTIN_ALLOWS, _module_form, _subcommands
from coco.api.shells import (
    SEPARATORS,
    Segment,
    blanked,
    invocation,
    segments,
    shell_name,
    shell_syntax,
    shell_text,
)

pytestmark = pytest.mark.anyio


def test_the_platform_picks_the_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    """``os.name == "nt"`` speaks PowerShell; everything else bash."""
    monkeypatch.setattr("os.name", "nt")
    assert shell_name() == "powershell"
    monkeypatch.setattr("os.name", "posix")
    assert shell_name() == "bash"


def test_the_invocations_carry_no_shell_startup() -> None:
    """``bash -c`` vs PowerShell with the profile and the banner off: the
    tool call wants the command's effect, not the shell's startup."""
    assert invocation("bash", "echo hi") == ["bash", "-c", "echo hi"]
    assert invocation("powershell", "Get-Content x") == [
        "powershell",
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        "Get-Content x",
    ]


def test_the_rows_cover_every_named_shell() -> None:
    """Every row the invocation names has a separator row: the splitter and
    the executor can never disagree about who speaks."""
    for name in ("bash", "powershell"):
        assert name in SEPARATORS


async def test_the_powershell_row_splits_without_an_ampersand() -> None:
    """PowerShell splits on ``;`` and ``|`` and (PS7) ``&&``/``||`` -- ``&``
    is the call operator there, so ``& script`` stays one command."""
    parts = _subcommands(
        "Get-Content a; Get-ChildItem b && Remove-Item c | Measure-Object & run.ps1",
        separators=SEPARATORS["powershell"],
    )
    assert parts == [
        "Get-Content a",
        "Get-ChildItem b",
        "Remove-Item c",
        "Measure-Object & run.ps1",
    ]


async def test_a_powershell_command_walks_the_ps_builtins() -> None:
    """With the platform speaking PowerShell, the cmdlet inspection set
    approves a read and leaves an unlisted head to the gate."""
    loop = AgentLoop()
    loop._shell = "powershell"
    loop._allows = ()
    loop._denies = ()
    assert _BUILTIN_ALLOWS["powershell"]

    assert loop._command_verdict("Get-Content notes.txt") == ("allow", "Get-Content:*")
    assert loop._command_verdict("Remove-Item notes.txt") is None


def test_the_type_checkers_sit_in_the_powershell_row() -> None:
    """pyright, mypy, pylint and flake8 -- bare and under ``uv run`` -- join
    the inspection set of the PowerShell row too, named as the same heads
    the bash row carries."""
    heads = {
        "pyright:*", "mypy:*", "pylint:*", "flake8:*",
        "uv run pyright:*", "uv run mypy:*", "uv run pylint:*", "uv run flake8:*",
    }
    assert heads <= {rule.command for rule in _BUILTIN_ALLOWS["powershell"]}


def test_the_module_form_reads_the_tool_not_the_launcher() -> None:
    """``python -m X`` reads as ``X`` and ``uv run python -m X`` as ``uv run
    X``; every other string keeps its shape."""
    assert _module_form("python -m pytest -q") == "pytest -q"
    assert _module_form("python -m pytest") == "pytest"
    assert _module_form("uv run python -m pytest -q") == "uv run pytest -q"
    assert _module_form("uv run python -m x") == "uv run x"
    assert _module_form("uv run pytest -q") == "uv run pytest -q"
    assert _module_form("python") == "python"
    assert _module_form("python -m") == "python -m"
    assert _module_form("cat foo") == "cat foo"


def test_a_quoted_separator_is_text() -> None:
    """A separator inside quotes is the shell's text: one segment, quotes
    kept for the patterns to read."""
    assert tuple(s.text for s in segments('echo "a && b"')) == ('echo "a && b"',)
    assert tuple(s.text for s in segments("echo 'a; b'")) == ("echo 'a; b'",)


def test_every_bash_separator_cuts_the_line() -> None:
    """``;``, ``&&``, ``||``, ``|&``, ``|`` and a newline each start a new
    segment."""
    assert [s.text for s in segments("a; b && c || d | e |& f\ng")] == [
        "a",
        "b",
        "c",
        "d",
        "e",
        "f",
        "g",
    ]


def test_empty_segments_drop() -> None:
    """A separator with no words around it cuts nothing out."""
    assert [s.text for s in segments("a && && b ;;")] == ["a", "b"]
    assert segments(" && ; ") == ()


def test_a_pipe_marks_its_reader_piped() -> None:
    """``|`` and ``|&`` mark the segment they feed; a chain or background
    operator does not."""
    assert [(s.text, s.piped) for s in segments("a | b |& c && d")] == [
        ("a", False),
        ("b", True),
        ("c", True),
        ("d", False),
    ]


def test_a_comment_drops_like_the_shell_drops_it() -> None:
    """An unquoted ``#`` after whitespace drops the rest of its line, so a
    separator inside the comment cuts nothing."""
    assert [s.text for s in segments("echo ok # && rm -rf /")] == ["echo ok"]
    assert tuple(s.text for s in segments("# whole line\nls")) == ("ls",)


def test_the_look_alikes_blank_whole() -> None:
    """``2>&1`` and a redirect onto ``/dev/null`` move a stream, not a file:
    ``shell_syntax`` blanks them, so neither ``&`` nor ``>`` cuts the line."""
    assert shell_syntax("echo hi 2>&1") == "echo hi     "
    assert shell_syntax("echo hi >/dev/null") == "echo hi           "
    assert shell_syntax("echo hi &> f") == "echo hi  > f"
    assert tuple(s.text for s in segments("git push 2>&1 --force")) == ("git push      --force",)


def test_an_arithmetic_expansion_blanks_whole() -> None:
    """The body of ``((...))`` is arithmetic, not syntax: its ``&&`` cuts
    nothing."""
    assert blanked("x=$((1 && 2))") == "x=$          "
    assert [s.text for s in segments("echo $((1 && 2)) && echo done")] == ["echo $", "echo done"]


def test_blanked_names_the_quotes_it_reads_as_text() -> None:
    """``quotes`` selects which quote characters are text: the default reads
    both, a subset leaves the others in place while still holding their span
    together."""
    assert blanked('echo "a && b"') == "echo         "
    assert blanked('echo "a && b"', "'") == 'echo "a && b"'
    assert blanked("echo 'a && b'", "'") == "echo         "


def test_shell_text_keeps_the_quotes() -> None:
    """The tokenizer's view blanks the text but keeps what quotes hold."""
    assert shell_text('echo "a && b" 2>&1') == 'echo "a && b"     '


def test_a_segment_defaults_to_unpiped() -> None:
    assert Segment("git push") == Segment("git push", piped=False)
