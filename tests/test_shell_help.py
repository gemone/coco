"""``shell_help``: the local lookup first, the tldr pages through
``web_fetch`` when it has nothing.

The tests never touch the network: the page fetch is the injected
``web_fetch`` callable, so a 404, a hit and a failure are all scripted. The
machine lookup is monkeypatched for the same reason -- a test box may or may
not have ``man``, and neither answer should change what the tool does.
"""

from types import SimpleNamespace

import pytest
from coco.tools import shell_help
from coco.tools.shell_help import (
    ShellHelp,
    _command_name,
    _is_bash,
    _local_bash,
    _local_powershell,
    _tldr_urls,
    _trim,
)
from coco.tools.views import ToolDisplays

pytestmark = pytest.mark.anyio

VIEWS = ToolDisplays()

PAGES = "https://pages.example/tldr"

#: A tldr page as the repository ships it: the command's title, one line of
#: description, and a few examples.
PAGE = "# ls\n\n> List directory contents.\n\n- List files one per line:\n\n`ls -1`\n"


class Fetch:
    """A scripted ``web_fetch``: the path after the base (``common/ls.md``) or
    the bare file name -> body map, a 404 for anything the script does not
    name, and every request recorded."""

    def __init__(self, **pages: str) -> None:
        self.pages = pages
        self.urls: list[str] = []

    async def __call__(self, arguments):
        url = arguments["url"]
        self.urls.append(url)
        tail = url.split("/tldr/", 1)[-1]
        for suffix, body in self.pages.items():
            if tail.endswith(suffix):
                return body
        raise ValueError(f"{url}: HTTP 404")


def help_tool(fetch, shell="bash", pages=PAGES, max_chars=6000) -> ShellHelp:
    return ShellHelp(
        "bash" if shell == "bash" else "pwsh", shell, pages, max_chars, fetch=fetch
    )


async def test_a_tldr_page_is_fetched_through_the_injected_fetch(monkeypatch):
    """The machine has nothing, so the page comes from the tldr tree -- and it
    comes through ``web_fetch``, never from this module's own network call."""
    monkeypatch.setattr(shell_help, "_local", lambda executable, name, shell: "")
    fetch = Fetch(**{"ls.md": PAGE})
    out = await help_tool(fetch).run({"command": "ls"})
    assert out.startswith("[tldr: common/ls.md]\n# ls")
    assert fetch.urls == [f"{PAGES}/common/ls.md"]


async def test_the_machine_answer_wins_and_no_page_is_fetched(monkeypatch):
    """A machine that has the documentation answers first; the fetch is never
    called."""
    monkeypatch.setattr(
        shell_help, "_local", lambda executable, name, shell: "LS(1)  User Commands"
    )
    fetch = Fetch(**{"ls.md": PAGE})
    out = await help_tool(fetch).run({"command": "ls"})
    assert out.startswith("[man] ls\nLS(1)")
    assert fetch.urls == []


async def test_a_bash_builtin_is_labelled_help_not_man(monkeypatch):
    """``cd`` is a builtin: the source word is ``help``, not a man page."""
    monkeypatch.setattr(shell_help, "_local", lambda executable, name, shell: "cd: cd [-L|[-P")
    out = await help_tool(Fetch()).run({"command": "cd"})
    assert out.startswith("[help] cd\n")


async def test_a_powershell_answer_is_labelled_get_help(monkeypatch):
    monkeypatch.setattr(
        shell_help, "_local", lambda executable, name, shell: "NAME\n    Get-ChildItem"
    )
    out = await help_tool(Fetch(), shell="powershell").run({"command": "Get-ChildItem"})
    assert out.startswith("[Get-Help] Get-ChildItem\n")


async def test_a_missing_page_falls_through_the_contexts(monkeypatch):
    """``common`` is tried before ``linux``, and the first hit wins; the page
    that answered is the one the result names."""
    monkeypatch.setattr(shell_help.sys, "platform", "linux")
    monkeypatch.setattr(shell_help, "_local", lambda executable, name, shell: "")
    fetch = Fetch(**{"linux/ripgrep.md": PAGE})
    out = await help_tool(fetch).run({"command": "ripgrep"})
    assert out.startswith("[tldr: linux/ripgrep.md]")
    assert fetch.urls == [f"{PAGES}/common/ripgrep.md", f"{PAGES}/linux/ripgrep.md"]


async def test_a_powershell_page_is_looked_up_lowercased_in_windows(monkeypatch):
    """The repository lowercases its file names, and a cmdlet's page lives in
    ``windows`` before ``common``."""
    monkeypatch.setattr(shell_help, "_local", lambda executable, name, shell: "")
    fetch = Fetch(**{"get-childitem.md": "# Get-ChildItem\n"})
    out = await help_tool(fetch, shell="powershell").run({"command": "Get-ChildItem"})
    assert out.startswith("[tldr: windows/get-childitem.md]")
    assert fetch.urls == [f"{PAGES}/windows/get-childitem.md"]


async def test_a_command_nobody_knows_names_both_sources(monkeypatch):
    monkeypatch.setattr(shell_help, "_local", lambda executable, name, shell: "")
    with pytest.raises(ValueError, match="neither the machine's help nor the tldr pages"):
        await help_tool(Fetch()).run({"command": "nonesuch"})


async def test_an_empty_pages_setting_leaves_only_the_machine(monkeypatch):
    """``tools.shell_help_pages: ""`` turns the remote lookup off, and the
    error says so instead of an empty result."""
    monkeypatch.setattr(shell_help, "_local", lambda executable, name, shell: "")
    with pytest.raises(ValueError, match=r"tools\.shell_help_pages is empty"):
        await help_tool(Fetch(), pages="").run({"command": "ls"})


def test_a_path_or_a_line_is_not_a_command_name():
    """A page is looked up by a bare word: a path or a whole command line is
    refused rather than fetched as a nonsense file name."""
    assert _command_name(" ls ") == "ls"
    assert _command_name("Get-ChildItem") == "Get-ChildItem"
    assert _command_name("./bin/ls") == ""
    assert _command_name("ls -la") == ""


async def test_an_invalid_name_is_refused_before_any_lookup(monkeypatch):
    monkeypatch.setattr(shell_help, "_local", lambda executable, name, shell: "")
    with pytest.raises(ValueError, match="one bare command name"):
        await help_tool(Fetch()).run({"command": "ls -la"})


def test_a_long_page_is_trimmed_at_a_line_boundary():
    long = "\n".join(f"line {no:03d}" for no in range(200))
    out = _trim(long, 400)
    assert out.endswith("… (clipped; the page continues)")
    assert out.startswith("line 000")
    assert len(out) <= 400 + 40


def test_the_page_urls_follow_the_family_contexts(monkeypatch):
    monkeypatch.setattr(shell_help.sys, "platform", "linux")
    assert _tldr_urls("LS", "bash", PAGES) == [
        f"{PAGES}/common/ls.md",
        f"{PAGES}/linux/ls.md",
    ]
    assert _tldr_urls("Get-Item", "powershell", PAGES) == [
        f"{PAGES}/windows/get-item.md",
        f"{PAGES}/common/get-item.md",
    ]


def test_the_view_names_the_source_as_its_status():
    """The rail row's status says where the documentation came from."""
    out = "[tldr: common/ls.md]\n# ls\n\n> List directory contents.\n"
    view = VIEWS.tool_view(tool="shell_help", arguments={"command": "ls"}, result=out, duration=0.2)
    assert view is not None
    assert (view.headline, view.meta, view.body) == ("ls", "via tldr: common/ls.md", out)
    assert view.syntax == "text"


def test_an_error_result_is_a_failed_view():
    view = VIEWS.tool_view(
        tool="shell_help",
        arguments={"command": "nonesuch"},
        result="(error: shell_help: no bash documentation for 'nonesuch')",
        duration=0.1,
    )
    assert view is not None
    assert view.failed is True


def test_option_like_command_names_are_refused():
    assert _command_name("--help") == ""
    assert _command_name("-h") == ""
    assert _command_name("ls") == "ls"
    assert _command_name("Get-ChildItem") == "Get-ChildItem"


async def test_option_like_command_is_rejected_before_lookup(monkeypatch):
    def unexpected_run(*_args, **_kwargs):
        raise AssertionError("a command lookup must not run for an option-like name")

    monkeypatch.setattr(shell_help.subprocess, "run", unexpected_run)

    with pytest.raises(ValueError, match="one bare command name"):
        await help_tool(Fetch(), pages="").run({"command": "--help"})


def test_local_bash_passes_man_page_after_option_separator(monkeypatch):
    calls: list[list[str]] = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout="LS(1)  User Commands")

    monkeypatch.setattr(shell_help.shutil, "which", lambda name: "/usr/bin/man")
    monkeypatch.setattr(shell_help.subprocess, "run", fake_run)

    assert _local_bash("bash", "ls") == "LS(1)  User Commands"
    assert calls == [["man", "-P", "cat", "--", "ls"]]


def test_a_bash_executable_is_recognised_by_its_stem(monkeypatch):
    """``bash.exe`` and a full path to it are bash itself, not only the bare
    POSIX name."""
    assert _is_bash("bash")
    assert _is_bash("/usr/bin/bash")
    assert _is_bash(r"C:\Program Files\Git\bin\bash.exe")
    assert _is_bash("BASH.EXE")
    assert not _is_bash("/bin/sh")


def test_local_bash_decodes_as_utf8_and_accepts_bash_exe(monkeypatch):
    """The local help subprocess decodes as UTF-8 with replacement, so a
    Windows locale cannot garble output or raise through; ``bash.exe`` reaches
    the builtin help path."""
    calls: list[tuple[list[str], dict]] = []

    def fake_run(argv, **kwargs):
        calls.append((argv, kwargs))
        return SimpleNamespace(returncode=0, stdout="cd: cd [-L|[-P")

    monkeypatch.setattr(shell_help.subprocess, "run", fake_run)

    out = _local_bash(r"C:\Program Files\Git\bin\bash.exe", "cd")

    assert out == "cd: cd [-L|[-P"
    assert calls[0][0][0] == r"C:\Program Files\Git\bin\bash.exe"
    assert calls[0][1]["encoding"] == "utf-8"
    assert calls[0][1]["errors"] == "replace"


def test_local_lookup_treats_a_decode_failure_as_unavailable(monkeypatch):
    """A decode error from the local subprocess is reported as no local help,
    never propagated past the tool."""

    def broken_run(_argv, **_kwargs):
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid byte")

    monkeypatch.setattr(shell_help.subprocess, "run", broken_run)
    monkeypatch.setattr(shell_help.shutil, "which", lambda name: None)

    assert _local_bash("/bin/bash", "cd") == ""
    assert _local_powershell("pwsh", "Get-Item") == ""


def test_local_powershell_sets_utf8_console_encoding_and_decodes_it(monkeypatch):
    """PowerShell is asked for UTF-8 console output before Get-Help, and the
    subprocess decodes as UTF-8 with replacement."""
    calls: list[tuple[list[str], dict]] = []

    def fake_run(argv, **kwargs):
        calls.append((argv, kwargs))
        return SimpleNamespace(returncode=0, stdout="NAME\n    Get-Item")

    monkeypatch.setattr(shell_help.subprocess, "run", fake_run)

    out = _local_powershell("pwsh", "Get-Item")

    assert out == "NAME\n    Get-Item"
    command = calls[0][0][-1]
    assert "[Console]::OutputEncoding=[Text.Encoding]::UTF8" in command
    assert "Get-Help 'Get-Item' -Full" in command
    assert calls[0][1]["encoding"] == "utf-8"
    assert calls[0][1]["errors"] == "replace"


def test_macos_bash_pages_include_the_osx_context(monkeypatch):
    """On macOS the bash lookup tries ``osx`` after ``common``; other hosts
    are unaffected."""
    monkeypatch.setattr(shell_help.sys, "platform", "darwin")
    assert _tldr_urls("LS", "bash", PAGES) == [
        f"{PAGES}/common/ls.md",
        f"{PAGES}/osx/ls.md",
        f"{PAGES}/linux/ls.md",
    ]
    assert _tldr_urls("Get-Item", "powershell", PAGES) == [
        f"{PAGES}/windows/get-item.md",
        f"{PAGES}/common/get-item.md",
    ]


async def test_a_macos_page_is_fetched_from_osx(monkeypatch):
    monkeypatch.setattr(shell_help.sys, "platform", "darwin")
    monkeypatch.setattr(shell_help, "_local", lambda executable, name, shell: "")
    fetch = Fetch(**{"osx/ls.md": PAGE})

    out = await help_tool(fetch).run({"command": "ls"})

    assert out.startswith("[tldr: osx/ls.md]")
    assert fetch.urls == [f"{PAGES}/common/ls.md", f"{PAGES}/osx/ls.md"]
