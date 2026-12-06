"""The shell contract: platform choice, invocations, separator rows.

``shells.shell_name`` decides by platform; ``invocation`` names the process
the tool starts; ``SEPARATORS`` drives the loop's quote-aware splitter. The
tests pin all three, plus the PowerShell splitter behavior, since the rows
are facts the loop and the tool must agree on.
"""

import pytest
from coco.agent.loop import AgentLoop, _BUILTIN_ALLOWS, _module_form, _subcommands
from coco.api.shells import SEPARATORS, invocation, shell_name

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
