"""The shell contract: platform choice, invocations, separator rows, and the
shell text vocabulary.

``shells.shell_name`` decides by platform; ``invocation`` names the process
the tool starts; ``SEPARATORS`` drives the loop's quote-aware splitter.
``blanked``/``shell_syntax``/``shell_text``/``segments`` are the one view the
command policy and the reviewer read. The tests pin all of it, plus the
PowerShell splitter behavior, since the rows are facts the loop and the tool
must agree on.
"""

from pathlib import Path

import pytest
from coco.agent.loop import AgentLoop, CommandRule, _BUILTIN_ALLOWS, _module_form, _subcommands
from coco.api.shells import (
    SEPARATORS,
    Segment,
    blanked,
    family,
    invocation,
    invoked_views,
    segments,
    shell_executable,
    shell_name,
    shell_path,
    shell_syntax,
    shell_text,
)

pytestmark = pytest.mark.anyio


def test_the_platform_picks_the_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    """``os.name == "nt"`` speaks PowerShell; everything else bash."""
    monkeypatch.delenv("COCO_SHELL", raising=False)
    monkeypatch.setattr("os.name", "nt")
    assert shell_name() == "powershell"
    monkeypatch.setattr("os.name", "posix")
    assert shell_name() == "bash"


def test_the_configured_shell_wins_over_the_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    """``COCO_SHELL`` is how a session on POSIX says it speaks PowerShell (or
    zsh): the platform cannot see the terminal it was started from."""
    monkeypatch.setattr("os.name", "posix")
    for configured, expected in (
        ("pwsh", "powershell"),
        ("powershell", "powershell"),
        ("/opt/pwsh-bin-7.6/pwsh", "powershell"),
        ("zsh", "bash"),
        ("/bin/sh", "bash"),
    ):
        monkeypatch.setenv("COCO_SHELL", configured)
        assert shell_name() == expected, configured


def test_a_shell_path_reads_as_its_family() -> None:
    """A path is matched on its casefolded basename, POSIX or Windows
    spelling, with a trailing ``.exe`` dropped, so a configured binary names
    the family whose row and invocation it gets."""
    assert family("/opt/pwsh-bin-7.6/pwsh") == "powershell"
    assert family("C:\\Program Files\\PowerShell\\7\\pwsh.exe") == "powershell"
    assert family("C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\PowerShell.EXE") == "powershell"
    assert family("PWSH.EXE") == "powershell"
    assert family("PowerShell.EXE") == "powershell"
    assert family("/bin/zsh") == "bash"
    assert family("bash") == "bash"
    assert family("BASH.EXE") == "bash"
    assert family("powershell") == "powershell"


def test_an_unsupported_shell_is_refused_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """A shell outside the table is a configuration error naming the
    supported families -- never a silent bash."""
    monkeypatch.setenv("COCO_SHELL", "fish")
    with pytest.raises(ValueError, match=r"unsupported shell 'fish'; supported: bash"):
        shell_name()


def test_the_configured_path_is_the_started_executable(monkeypatch: pytest.MonkeyPatch) -> None:
    """A configured name or path is what the invocation starts, so a box
    with ``pwsh`` and no ``powershell`` still runs PowerShell."""
    import shutil

    monkeypatch.setenv("COCO_SHELL", "bash")
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is not on PATH on this host")
    assert shell_executable() == bash
    assert invocation("bash", "echo hi", shell_executable()) == [bash, "-c", "echo hi"]

    # A path that is not an executable is refused where it is read.
    monkeypatch.setenv("COCO_SHELL", "/nonexistent/pwsh")
    with pytest.raises(ValueError, match="no such executable"):
        shell_executable()


def test_the_unconfigured_shell_keeps_its_plain_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing configured: the family's own name, for ``PATH`` to resolve."""
    monkeypatch.delenv("COCO_SHELL", raising=False)
    monkeypatch.setattr("coco.api.shells.shutil.which", lambda name: None)
    monkeypatch.setattr("os.name", "posix")
    assert shell_executable() == "bash"
    monkeypatch.setattr("os.name", "nt")
    assert shell_executable() == "powershell"


def test_default_powershell_falls_back_to_pwsh(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unconfigured PowerShell prefers ``powershell`` and falls back to
    ``pwsh`` when that is absent -- never a bare name the box cannot exec."""
    monkeypatch.delenv("COCO_SHELL", raising=False)
    monkeypatch.setattr("os.name", "nt")
    found = {"pwsh": "/fake/pwsh"}
    monkeypatch.setattr("coco.api.shells.shutil.which", lambda name: found.get(name))
    assert shell_path() == "/fake/pwsh"
    assert shell_executable() == "pwsh"

    found["powershell"] = "/fake/powershell.exe"
    assert shell_path() == "/fake/powershell.exe"
    assert shell_executable() == "powershell"


def test_bash_default_never_falls_back_to_pwsh(monkeypatch: pytest.MonkeyPatch) -> None:
    """A bash default ignores a stray ``pwsh`` on ``PATH``: the fallback is
    PowerShell's alone."""
    monkeypatch.delenv("COCO_SHELL", raising=False)
    monkeypatch.setattr("os.name", "posix")
    monkeypatch.setattr(
        "coco.api.shells.shutil.which", lambda name: "/fake/pwsh" if name == "pwsh" else None
    )
    assert shell_path() == "bash"
    assert shell_executable() == "bash"


def test_the_powershell_pwsh_fallback_is_not_windows_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fallback is the family's own: whenever the session shell is
    PowerShell and ``powershell`` is absent, ``pwsh`` is chosen, whatever
    the platform."""
    monkeypatch.delenv("COCO_SHELL", raising=False)
    monkeypatch.setattr("os.name", "posix")
    monkeypatch.setattr("coco.api.shells.shell_name", lambda: "powershell")
    monkeypatch.setattr(
        "coco.api.shells.shutil.which", lambda name: "/fake/pwsh" if name == "pwsh" else None
    )
    assert shell_path() == "/fake/pwsh"
    assert shell_executable() == "pwsh"


def test_windows_a_configured_path_checks_pathext_not_os_access(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A configured Windows path is judged by ``PATHEXT``, not the unreliable
    ``os.access(X_OK)``; an extensionless file is refused."""
    monkeypatch.setattr("os.name", "nt")
    monkeypatch.setattr("coco.api.shells.shutil.which", lambda name: None)

    def forbidden(*args, **kwargs):
        raise AssertionError("os.access(X_OK) is unreliable on Windows")

    monkeypatch.setattr("coco.api.shells.os.access", forbidden)
    found = tmp_path / "pwsh.EXE"
    found.write_text("")
    monkeypatch.setenv("COCO_SHELL", str(found))
    assert shell_path() == str(found)

    plain = tmp_path / "pwsh"
    plain.write_text("")
    monkeypatch.setenv("COCO_SHELL", str(plain))
    with pytest.raises(ValueError, match="no such executable"):
        shell_path()


def test_the_invocations_carry_no_shell_startup() -> None:
    """``bash -c`` vs PowerShell with the profile and the banner off: the
    tool call wants the command's effect, not the shell's startup."""
    assert invocation("bash", "echo hi") == ["bash", "-c", "echo hi"]
    assert invocation("powershell", "Get-Content x") == [
        "powershell",
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        "[Console]::OutputEncoding=[Text.Encoding]::UTF8; Get-Content x",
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


async def test_a_powershell_command_walks_the_ps_builtins(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the platform speaking PowerShell, the cmdlet inspection set
    approves a read and leaves an unlisted head to the gate."""
    monkeypatch.setenv("COCO_SHELL", "powershell")
    loop = AgentLoop()
    loop._shell = "powershell"
    loop._allows = ()
    loop._denies = ()
    assert _BUILTIN_ALLOWS["powershell"]

    assert loop._command_verdict("Get-Content notes.txt", cwd=Path.cwd()) == ("allow", "Get-Content:*")
    assert loop._command_verdict("Remove-Item notes.txt", cwd=Path.cwd()) is None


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


def test_ansi_c_quoting_holds_the_span_and_lets_a_chain_split() -> None:
    """bash's ``$'...'`` is a quoted span with backslash escapes: ``\\'``
    stays inside it, the closing quote ends it, and the separator after cuts
    the line instead of the span swallowing the rest."""
    command = "echo $'\\''; rm -rf /"
    assert [s.text for s in segments(command)] == ["echo $'\\''", "rm -rf /"]
    assert blanked(command) == "echo " + " " * len("$'\\''") + "; rm -rf /"
    assert shell_text(command) == command
    assert _subcommands(command) == ["echo $'\\''", "rm -rf /"]


def test_ansi_c_quoting_consumes_escaped_backslashes_and_quotes() -> None:
    """Inside ``$'...'`` a backslash takes the next character with it, so
    ``\\\\`` is an escaped backslash and the quote after it closes the span."""
    command = "echo $'\\\\'; rm -rf /"
    assert [s.text for s in segments(command)] == ["echo $'\\\\'", "rm -rf /"]
    assert _subcommands(command) == ["echo $'\\\\'", "rm -rf /"]


def test_ansi_c_quoting_needs_an_unescaped_dollar() -> None:
    """``\\$'...'`` is a literal dollar followed by a plain single-quoted
    span: backslash is ordinary in a plain span, so its quote still closes
    it and the chain splits."""
    command = "echo \\$'a\\'; rm -rf /"
    assert [s.text for s in segments(command)] == ["echo \\$'a\\'", "rm -rf /"]
    assert blanked(command) == "echo \\$    ; rm -rf /"
    assert shell_text(command) == command
    assert _subcommands(command) == ["echo \\$'a\\'", "rm -rf /"]


def test_plain_single_quotes_keep_no_backslash_escapes() -> None:
    """A plain ``'...'`` span has no backslash escaping: the quote after a
    backslash still closes it, unlike ANSI-C quoting."""
    command = "echo 'a\\'; rm -rf /"
    assert [s.text for s in segments(command)] == ["echo 'a\\'", "rm -rf /"]
    assert blanked(command) == "echo " + " " * len("'a\\'") + "; rm -rf /"
    assert shell_text(command) == command


def test_blanked_reads_ansi_c_quoting_by_the_single_quote_option() -> None:
    """``$'...'`` is blanked only when ``'`` is in ``quotes``; otherwise the
    span stays in place as one quoted unit."""
    command = "echo $'a && b'; rm"
    blanked_span = "echo " + " " * len("$'a && b'") + "; rm"
    assert blanked(command) == blanked_span
    assert blanked(command, "'") == blanked_span
    assert blanked(command, '"') == command


def test_powershell_does_not_read_ansi_c_quoting() -> None:
    """ANSI-C quoting is bash's: PowerShell keeps backslash ordinary in its
    single-quoted span and reads the following quotes as doubled text, not
    an escaped quote."""
    command = "echo $'\\''; rm -rf /"
    assert [s.text for s in segments(command, shell="bash")] == ["echo $'\\''", "rm -rf /"]
    assert [s.text for s in segments(command, shell="powershell")] == [command]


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


def test_a_comment_starts_at_a_token_boundary() -> None:
    """An unquoted ``#`` begins a comment at line start, after whitespace,
    and after a token-breaking character (``;``, ``|``, ``&``); a ``#``
    inside a word stays text, in both families."""
    for shell in ("bash", "powershell"):
        assert blanked("echo a;# c", shell=shell) == "echo a;   "
        assert blanked("echo a |# c", shell=shell) == "echo a |   "
        assert blanked("echo a &# c", shell=shell) == "echo a &   "
        assert blanked("echo a#b", shell=shell) == "echo a#b"
    assert [s.text for s in segments("echo a;# c\nls")] == ["echo a", "ls"]
    assert [s.text for s in segments("echo a |# c\nls", shell="powershell")] == ["echo a", "ls"]
    assert [s.text for s in segments("echo a &# c\nls", shell="powershell")] == ["echo a &", "ls"]


def test_the_splitter_drops_only_the_commented_line() -> None:
    """A comment drops its own line only: the command on the next line is
    still split and meets the rules."""
    assert _subcommands("ls # c\nrm x") == ["ls", "rm x"]
    assert _subcommands("ls # c\nrm x", shell="powershell") == ["ls", "rm x"]
    assert _subcommands("ls;#c\npwd") == ["ls", "pwd"]
    assert _subcommands("ls |#c\npwd", shell="powershell") == ["ls", "pwd"]
    assert _subcommands("ls &#c\npwd") == ["ls", "pwd"]
    assert _subcommands("ls &#c\npwd", shell="powershell") == ["ls &", "pwd"]
    assert _subcommands("echo a#b") == ["echo a#b"]


def test_powershell_invoked_views_strip_operator_and_first_token_quotes() -> None:
    """The invoked view strips a leading call/dot-source operator and the
    first token's quotes; the raw view stays present and bash has only its
    raw view."""
    assert invoked_views("& Remove-Item -Recurse C:\\x", shell="powershell") == (
        "& Remove-Item -Recurse C:\\x",
        "Remove-Item -Recurse C:\\x",
    )
    assert invoked_views("& 'Remove-Item' -Recurse C:\\x", shell="powershell") == (
        "& 'Remove-Item' -Recurse C:\\x",
        "Remove-Item -Recurse C:\\x",
    )
    assert invoked_views('. "Remove-Item" -Recurse C:\\x', shell="powershell") == (
        '. "Remove-Item" -Recurse C:\\x',
        "Remove-Item -Recurse C:\\x",
    )
    assert invoked_views("& git push --force", shell="powershell") == (
        "& git push --force",
        "git push --force",
    )
    assert invoked_views("Get-Item x", shell="powershell") == ("Get-Item x",)
    assert invoked_views("& Remove-Item -Recurse", shell="bash") == ("& Remove-Item -Recurse",)


async def test_a_multiline_comment_keeps_the_next_line_in_the_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ``#`` comment hides only its line: a destructive command on the
    next line still denies, and a harmless one still allows."""
    monkeypatch.setenv("COCO_SHELL", "bash")
    loop = AgentLoop()
    loop._shell = "bash"
    loop._allows = ()
    loop._denies = (CommandRule(command="rm:*"),)
    assert loop._command_verdict("echo ok # c\nrm x", cwd=Path.cwd()) == ("deny", "rm:*")
    assert loop._command_verdict("echo ok # rm x\npwd", cwd=Path.cwd()) == ("allow", "echo:*")

    monkeypatch.setenv("COCO_SHELL", "powershell")
    ps = AgentLoop()
    ps._shell = "powershell"
    ps._allows = ()
    ps._denies = (CommandRule(command="Remove-Item:*"),)
    assert ps._command_verdict("Get-Content a # c\nRemove-Item x", cwd=Path.cwd()) == ("deny", "Remove-Item:*")
    assert ps._command_verdict("Get-Content a # Remove-Item x\nGet-Location", cwd=Path.cwd()) == (
        "allow",
        "Get-Content:*",
    )


async def test_powershell_rules_match_invoked_views_and_case_insensitively(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PowerShell rules match the invoked view after stripping ``&``/``.``
    and first-token quotes, and compare case-insensitively; bash keeps its
    case-sensitive raw view."""
    monkeypatch.setenv("COCO_SHELL", "powershell")
    loop = AgentLoop()
    loop._shell = "powershell"
    loop._allows = ()
    loop._denies = (
        CommandRule(command="Remove-Item:*"),
        CommandRule(command="git push:*"),
    )
    for command in (
        "& Remove-Item -Recurse C:\\x",
        "& 'Remove-Item' -Recurse C:\\x",
        ". Remove-Item -Recurse C:\\x",
        "remove-item -recurse C:\\x",
        "& git push --force",
    ):
        expected = "git push:*" if "git push" in command else "Remove-Item:*"
        assert loop._command_verdict(command, cwd=Path.cwd()) == ("deny", expected), command

    loop._denies = ()
    assert loop._command_verdict("get-content x", cwd=Path.cwd()) == ("allow", "Get-Content:*")
    assert loop._command_verdict("GET-CONTENT x", cwd=Path.cwd()) == ("allow", "Get-Content:*")
    assert loop._command_verdict("& Get-Location", cwd=Path.cwd()) == ("allow", "Get-Location")
    assert loop._command_verdict("& 'Get-Location'", cwd=Path.cwd()) == ("allow", "Get-Location")

    monkeypatch.setenv("COCO_SHELL", "bash")
    bash = AgentLoop()
    bash._shell = "bash"
    bash._allows = (CommandRule(command="echo:*"),)
    bash._denies = ()
    assert bash._command_verdict("ECHO hi", cwd=Path.cwd()) is None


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


def test_an_arithmetic_expansion_keeps_its_command_substitution_visible() -> None:
    """Bash runs a ``$(...)`` or backtick substitution inside ``$((...))``
    and ``((...))``: the substitution stays in the blanked view, its body
    blanked by its own quote rules, so the segment still carries the hidden
    command and the bare ``((...))`` form is not an empty segment list."""
    command = "echo $(( $(touch x) + 1 ))"
    assert segments(command) == (Segment("echo $   $(touch x)", piped=False),)
    assert shell_syntax(command) == "echo $   $(touch x)       "
    assert segments("(( $(touch x) + 1 ))") == (Segment("(( $(touch x)     ))"),)
    assert segments("echo $(( `touch x` + 1 ))") == (Segment("echo $   `touch x`"),)
    assert [s.text for s in segments("echo $((1 && 2)) && echo done")] == ["echo $", "echo done"]


def test_a_bare_arithmetic_command_stays_a_segment() -> None:
    """A bare ``((...))`` command keeps its delimiters in the blanked view,
    so the split line carries it as a segment of its own instead of the line
    losing the command; a ``$((...))`` expansion stays blanked whole."""
    assert blanked("(( 1 + 2 ))") == "((       ))"
    assert blanked("x=$((1 + 2))") == "x=$         "
    assert [s.text for s in segments("cat x && (( 1 + 2 ))")] == [
        "cat x",
        "((       ))",
    ]


def test_a_quote_inside_a_substitution_does_not_swallow_the_chain() -> None:
    """A ``$(...)`` body is its own quote context: a quote inside it neither
    closes the surrounding double-quoted span nor opens an outer one, so the
    ``;`` after the substitution still cuts the line."""
    command = 'echo "$(printf "%s" "\'")" ; rm -rf /'
    assert [s.text for s in segments(command)] == ['echo "$(printf "%s" "\'")"', "rm -rf /"]
    assert _subcommands(command) == ['echo "$(printf "%s" "\'")"', "rm -rf /"]
    assert blanked(command) == "echo  $(printf         )  ; rm -rf /"


def test_a_quoted_substitution_body_stays_visible_to_segments() -> None:
    """A ``$(...)`` body inside double quotes is read the way an unquoted
    body is: its separators cut the line, so the inner command is a segment
    of its own and the plain quoted text around it stays text."""
    assert [s.text for s in segments('echo "$(echo ok && rm -rf /tmp/x)"')] == [
        'echo "$(echo ok',
        'rm -rf /tmp/x)"',
    ]
    assert [s.text for s in segments("echo $(echo ok && rm -rf /tmp/x)")] == [
        "echo $(echo ok",
        "rm -rf /tmp/x)",
    ]
    assert segments('echo "a && b"') == (Segment('echo "a && b"'),)
    assert segments('echo "a $(echo b)"') == (Segment('echo "a $(echo b)"'),)


def test_a_quote_inside_a_backtick_substitution_does_not_swallow_the_chain() -> None:
    """A backtick substitution inside double quotes is its own context: a
    quote inside it neither closes the surrounding double-quoted span nor
    opens an outer one, so the ``;`` after the span still cuts the line."""
    command = 'echo "`echo "\'"`" ; rm -rf /'
    assert [s.text for s in segments(command)] == ['echo "`echo "\'"`"', "rm -rf /"]
    assert _subcommands(command) == ['echo "`echo "\'"`"', "rm -rf /"]
    assert blanked(command) == "echo " + " " * (len(command) - len("echo ") - len(" ; rm -rf /")) + " ; rm -rf /"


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


def test_powershell_segments_keep_the_call_operator_whole() -> None:
    """PowerShell splits on ``;``, ``|``, ``&&``, ``||`` and newlines, while
    a top-level ``&`` is the call operator and stays part of its segment."""
    assert [s.text for s in segments("& 'C:\\x.exe' arg; Get-Item y | Measure-Object", shell="powershell")] == [
        "& 'C:\\x.exe' arg",
        "Get-Item y",
        "Measure-Object",
    ]
    assert [s.text for s in segments("Get-Content a & Get-Content b", shell="powershell")] == [
        "Get-Content a & Get-Content b"
    ]
    assert [(s.text, s.piped) for s in segments("a && b || c | d\ne", shell="powershell")] == [
        ("a", False),
        ("b", False),
        ("c", False),
        ("d", True),
        ("e", False),
    ]
    # The bash row still cuts on ``&`` by default.
    assert [s.text for s in segments("a & b")] == ["a", "b"]
    assert [s.text for s in segments("a & b", shell="bash")] == ["a", "b"]


def test_powershell_segments_follow_powershell_lexing() -> None:
    """PowerShell quoting, backtick escapes and comments are their own rules:
    ``''`` inside single quotes and a backtick-escaped byte are text, while
    backslash is ordinary and does not escape a separator."""
    assert [s.text for s in segments("Write-Output 'it''s; fine'; echo ok", shell="powershell")] == [
        "Write-Output 'it''s; fine'",
        "echo ok",
    ]
    assert [s.text for s in segments('Write-Output "a `"; b"', shell="powershell")] == [
        'Write-Output "a `"; b"',
    ]
    assert [s.text for s in segments("echo a`;b; echo c", shell="powershell")] == [
        "echo a`;b",
        "echo c",
    ]
    assert [s.text for s in segments("echo `#not-a-comment; echo ok", shell="powershell")] == [
        "echo `#not-a-comment",
        "echo ok",
    ]
    assert [s.text for s in segments("echo a\\; b", shell="powershell")] == ["echo a\\", "b"]
    assert [s.text for s in segments("echo ok # ; rm x", shell="powershell")] == ["echo ok"]
    assert tuple(s.text for s in segments("# whole line\nls", shell="powershell")) == ("ls",)
    assert blanked("Write-Output 'it''s; fine'", shell="powershell") == "Write-Output" + " " * (
        len("Write-Output 'it''s; fine'") - len("Write-Output")
    )


def test_powershell_null_stream_redirects_are_harmless() -> None:
    """PowerShell's ``$null`` is its NUL: ``2>$null`` and ``>$null`` (any
    case) blank whole like ``2>&1``; the bash row leaves them syntax."""
    assert shell_syntax("Get-Item x 2>$null", shell="powershell") == "Get-Item x" + " " * 8
    assert shell_syntax("Get-Item x >$null", shell="powershell") == "Get-Item x" + " " * 7
    assert shell_syntax("Get-Item x 2>$NULL", shell="powershell") == "Get-Item x" + " " * 8
    assert shell_syntax("Get-Item x 2>&1", shell="powershell") == "Get-Item x" + " " * 5
    assert tuple(s.text for s in segments("Get-Item x 2>$null", shell="powershell")) == ("Get-Item x",)
    assert tuple(
        s.text for s in segments("git push 2>$null --force", shell="powershell")
    ) == ("git push" + " " * 9 + "--force",)
    assert shell_syntax("Get-Item x 2>$null") == "Get-Item x 2>$null"
    assert tuple(s.text for s in segments("Get-Item x 2>$null")) == ("Get-Item x 2>$null",)


async def test_a_powershell_harmless_null_redirect_keeps_an_allow_match(monkeypatch: pytest.MonkeyPatch) -> None:
    """The loop's rule layer dispatches its redirect strip by shell: PowerShell
    ``2>$null``/``>$null`` strip, a writing redirect still disqualifies."""
    monkeypatch.setenv("COCO_SHELL", "powershell")
    loop = AgentLoop()
    loop._shell = "powershell"
    loop._allows = ()
    loop._denies = ()
    assert loop._command_verdict("Get-Content notes.txt 2>$null", cwd=Path.cwd()) == ("allow", "Get-Content:*")
    assert loop._command_verdict("Get-Content notes.txt >$null", cwd=Path.cwd()) == ("allow", "Get-Content:*")
    assert loop._command_verdict("Get-Content notes.txt > out.txt", cwd=Path.cwd()) is None
    # PowerShell backtick escaping reaches the loop splitter too.
    assert _subcommands("echo a`;b; echo c", shell="powershell") == ["echo a`;b", "echo c"]


def test_the_docs_row_is_the_shell_s_own_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each family's documentation lookup differs: ``man``/``--help``/``help``
    is POSIX, ``Get-Help`` is PowerShell -- the prompt names only its own."""
    from coco.tools import builtin

    assert "man <command> or <command> --help" in builtin._SHELL_PROMPTS["bash"].docs
    assert "help <builtin>" in builtin._SHELL_PROMPTS["bash"].docs
    assert "Get-Help" not in builtin._SHELL_PROMPTS["bash"].docs

    docs = builtin._SHELL_PROMPTS["powershell"].docs
    assert "Get-Help <command> -Full" in docs
    assert "Get-Help <command> -Parameter *" in docs
    assert "Get-Help about_<topic>" in docs
    assert "man <command>" not in docs
    assert "there is no man page for a cmdlet" in docs

    for prompt in builtin._SHELL_PROMPTS.values():
        assert prompt.docs in builtin._run_description(prompt)


async def test_the_run_command_prompt_speaks_the_platform_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    """The description and the ``command`` parameter name the shell the
    runner will actually start: bash's common commands and refusals on POSIX,
    PowerShell's cmdlets and dedicated-tool guidance on Windows, and no shell
    the platform does not run -- nor a refusal the policy cannot issue."""
    from coco.tools import builtin

    monkeypatch.setattr("coco.tools.builtin.shell_name", lambda: "bash")
    monkeypatch.setattr("coco.tools.builtin.shell_executable", lambda: "bash")
    bash = builtin.RunCommand()
    assert "with bash" in bash.description
    assert "cat, head, tail and grep" in bash.description
    assert "ls through glob" in bash.description
    assert "cd, pushd or popd segment is refused" in bash.description
    assert "a cd segment is refused" in bash.parameters["properties"]["cwd"]["description"]
    assert "man <command>" in bash.description
    assert "Get-Help" not in bash.description
    assert "Get-ChildItem" not in bash.description
    assert bash.parameters["properties"]["command"]["description"] == "one command line for bash"

    monkeypatch.setattr("coco.tools.builtin.shell_name", lambda: "powershell")
    monkeypatch.setattr("coco.tools.builtin.shell_executable", lambda: "pwsh")
    ps = builtin.RunCommand()
    assert "with PowerShell" in ps.description
    assert "use read_file for Get-Content and Select-String" in ps.description
    assert "glob for Get-ChildItem" in ps.description
    assert "web_fetch for Invoke-WebRequest" in ps.description
    assert "write_file or edit_file" in ps.description
    assert "Set-Content" in ps.description
    assert "a directory is declared with cwd, not with a cd or Set-Location segment" in ps.description
    assert "Set it instead of cd or Set-Location" in ps.parameters["properties"]["cwd"]["description"]
    assert "refused" not in ps.description
    assert "refused" not in ps.parameters["properties"]["cwd"]["description"]
    assert "Get-Help <command> -Full" in ps.description
    assert "man page" in ps.description
    assert "heredoc input are refused" not in ps.description
    assert "cat, head, tail and grep" not in ps.description
    assert ps.parameters["properties"]["command"]["description"] == "one command line for PowerShell"
    # The shared facts stay in both rows.
    for description in (bash.description, ps.description):
        assert "180 s" in description
        assert "background=true" in description
        assert "30000 characters" in description


@pytest.mark.parametrize(
    ("shell", "family"),
    [
        (None, "bash"),
        ("bash", "bash"),
        ("zsh", "bash"),
        ("powershell", "powershell"),
    ],
)
def test_the_run_command_prompt_matches_the_command_policy(
    monkeypatch: pytest.MonkeyPatch, shell: str | None, family: str
) -> None:
    """The description's refusal claims and the built-in policy speak for
    the same shell scope: the whole ``bash`` family (unset, ``bash``, ``zsh``)
    keeps the policy and its refusal wording, while the PowerShell family
    declines everything and its prompt names only guidance, never a refusal."""
    from coco.tools import builtin

    if shell is None:
        monkeypatch.delenv("COCO_SHELL", raising=False)
    else:
        monkeypatch.setenv("COCO_SHELL", shell)
    monkeypatch.setattr("os.name", "posix")
    monkeypatch.setattr("coco.tools.builtin.shell_executable", lambda: "")
    tool = builtin.RunCommand()
    description = tool.description
    cwd_description = tool.parameters["properties"]["cwd"]["description"]

    write_claim = "shell file writes" in description and "refused" in description
    cd_claim = "segment is refused" in description or "segment is refused" in cwd_description
    heredoc_claim = "heredoc input are refused" in description

    write = builtin._command_policy("echo hi > out.txt")
    cd = builtin._command_policy("cd /tmp")
    heredoc = builtin._command_policy("cat << EOF > f.txt")
    write_denied = write is not None and write.action == "deny"
    cd_denied = cd is not None and cd.action == "deny"
    heredoc_denied = heredoc is not None and heredoc.action == "deny"

    assert write_claim == write_denied == (family == "bash")
    assert cd_claim == cd_denied == (family == "bash")
    assert heredoc_claim == heredoc_denied == (family == "bash")
    if family == "powershell":
        assert "refused" not in description
        assert "refused" not in cwd_description
        assert builtin._command_policy("Set-Content x y") is None
        assert builtin._command_policy("Set-Location x") is None
    else:
        assert "Set-Content" not in description
        assert "Set-Location" not in description


def test_the_prompt_names_a_configured_shell_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """A shell configured by path is named in the description -- the session
    should see which binary its lines go to, not just the family's word."""
    from coco.tools import builtin

    monkeypatch.setattr("coco.tools.builtin.shell_name", lambda: "powershell")
    monkeypatch.setattr(
        "coco.tools.builtin.shell_executable", lambda: "/opt/pwsh-bin-7.6/pwsh"
    )
    description = builtin.RunCommand().description
    assert "with PowerShell (/opt/pwsh-bin-7.6/pwsh)" in description
    # The plain family name is not repeated as a path.
    monkeypatch.setattr("coco.tools.builtin.shell_executable", lambda: "powershell")
    assert "with PowerShell and" in builtin.RunCommand().description
