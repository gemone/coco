"""The header of a ``run_command`` result.

A finished command's result puts its status in a header before the first
``stdout:``/``stderr:`` section: an optional ``(timeout capped at ...)``
notice line followed by ``exit <n>``, optionally suffixed with `` (in
<path>)``. The loop's turn-guard classification and the plan harness's check
reader both parse that header; the grammar lives here once.
"""

from __future__ import annotations

import re

_EXIT_LINE = re.compile(r"^exit (-?\d+)(?: \(in .*\))?$")
_TIMEOUT_CAP_NOTICE = re.compile(r"^\(timeout capped at [^)]*\)$")
_TIMED_OUT_NOTE = re.compile(r"^\(timed out after [^)]*\)$")
_OUTPUT_SECTIONS = ("stdout:", "stderr:")


def parse_exit_header(raw: str) -> tuple[int | None, str]:
    """A command result's header exit code and the text after its header.

    Only the header before the first ``stdout:``/``stderr:`` section is
    consulted: its first non-empty line may be the ``exit <n>`` line -- with
    or without the `` (in <path>)`` suffix -- or a timeout-cap notice followed
    by that line. An ``exit 0`` printed by the command itself lives in an
    output section and never sets the status.

    When the header carries no exit line the result is ``(None, raw)``.
    Otherwise the returned text is everything after the header's exit line,
    stripped: empty when the command produced no output, and the ``stdout:``
    / ``stderr:`` sections when it did. A trailing ``(timed out after ...)``
    note is envelope text, not output, and never reaches the caller.
    """
    lines = raw.splitlines()
    # A timed-out command's trailing note is part of the envelope, not
    # command output: strip it so a silent timeout reads as a failed exit.
    if lines and _TIMED_OUT_NOTE.match(lines[-1]):
        lines = lines[:-1]
    header_end = len(lines)
    for index, line in enumerate(lines):
        if line in _OUTPUT_SECTIONS:
            header_end = index
            break
    header = [
        (index, line)
        for index, line in enumerate(lines[:header_end])
        if line.strip()
    ]
    if not header:
        return None, raw
    exit_position: int | None = None
    match: re.Match[str] | None = None
    index, line = header[0]
    match = _EXIT_LINE.match(line)
    if match is not None:
        exit_position = index
    elif _TIMEOUT_CAP_NOTICE.match(line) and len(header) > 1:
        index, line = header[1]
        match = _EXIT_LINE.match(line)
        if match is not None:
            exit_position = index
    if match is None or exit_position is None:
        return None, raw
    output = "\n".join(lines[exit_position + 1 :]).strip()
    return int(match.group(1)), output
