"""The tools plugin's changed-file note: what the model learns after a round."""

from __future__ import annotations

from typing import Any, cast

import pytest
from coco.api.hooks import RoundCall
from coco.api.models import Session, ToolCall
from coco.tools.builtin import CodingTools, WriteFile

pytestmark = pytest.mark.anyio


def executed(name: str, arguments: str, result: str) -> RoundCall:
    return RoundCall(call=ToolCall(id="call-1", name=name, arguments=arguments), result=result)


WRITE = executed(
    "write_file",
    '{"path": "a.py"}',
    "created a.py (2 lines, 10 bytes)\n+one\n+two",
)


def test_a_changed_file_reaches_the_model_once() -> None:
    """The first note names the path and its counts; the same round again has
    nothing new to say, so the next call is not handed a spent note."""
    tools = CodingTools()
    session = Session(id="s-1")

    note = tools.turn_notes(session, cast(Any, None), [WRITE])

    assert note is not None
    assert "a.py (created, +2 -0)" in note
    assert tools.turn_notes(session, cast(Any, None), [WRITE]) is None


def test_a_second_write_to_the_same_path_speaks_again() -> None:
    """A path is reported again only when its numbers changed: an edit after
    the write is a new fact the model should see."""
    tools = CodingTools()
    session = Session(id="s-2")
    tools.turn_notes(session, cast(Any, None), [WRITE])

    note = tools.turn_notes(
        session,
        cast(Any, None),
        [
            executed(
                "edit_file",
                '{"path": "a.py"}',
                "edited a.py (1 replaced; 2 -> 3 lines)\n--- a/a.py\n+++ b/a.py\n-one\n+three",
            )
        ],
    )

    assert note is not None
    assert "a.py (edited, +1 -1)" in note


def test_other_tools_and_failed_writes_are_not_changes() -> None:
    """Reads, searches and a write the loop refused never reach the note."""
    tools = CodingTools()
    session = Session(id="s-3")

    assert (
        tools.turn_notes(
            session,
            cast(Any, None),
            [
                executed("read_file", '{"path": "a.py"}', "hello"),
                executed("write_file", '{"path": "a.py"}', "(error: denied)"),
                executed(
                    "write_file",
                    '{"path": "a.py"}',
                    "(auto-review denied: too dangerous)\n+one",
                ),
            ],
        )
        is None
    )


def test_a_created_file_without_a_patch_still_reaches_the_model() -> None:
    """A new file's result carries no patch, only its head: its line count is
    still a change the next call should hear about."""
    tools = CodingTools()
    note = tools.turn_notes(
        Session(id="s-4"),
        cast(Any, None),
        [executed("write_file", '{"path": "new.py"}', "created new.py (3 lines, 20 bytes)")],
    )
    assert note is not None and "new.py (created, +3 -0)" in note


async def test_a_created_file_with_a_digest_footer_reports_its_lines(tmp_path) -> None:
    """A real write_file creation ends with the digest footer: its line count
    comes from the head line, not from the footer read as a patch."""
    result = await WriteFile(root=tmp_path).run(
        {"path": "a.py", "content": "one\ntwo\nthree\n"}
    )
    note = CodingTools().turn_notes(
        Session(id="s-5"),
        cast(Any, None),
        [executed("write_file", '{"path": "a.py"}', result)],
    )
    assert note is not None and "a.py (created, +3 -0)" in note


EDIT_ONE = executed(
    "edit_file",
    '{"path": "a.py"}',
    "edited a.py (1 replaced; 2 -> 3 lines)\n--- a/a.py\n+++ b/a.py\n-one\n+three",
)
EDIT_ONE_AGAIN = executed(
    "edit_file",
    '{"path": "a.py"}',
    "edited a.py (1 replaced; 3 -> 3 lines)\n--- a/a.py\n+++ b/a.py\n+four\n-three",
)


def test_a_later_turn_reports_a_matching_signature_again() -> None:
    """Turn 1's edit left signature ("edited", 1, 1) behind; turn 2 opens
    with the empty first call that resets the turn, so a second one-line
    edit with the same counts is reported again."""
    tools = CodingTools()
    session = Session(id="s-3")

    assert tools.turn_notes(session, cast(Any, None), [EDIT_ONE]) is not None
    # Turn 2's first model call sees no calls and says nothing.
    assert tools.turn_notes(session, cast(Any, None), []) is None
    note = tools.turn_notes(session, cast(Any, None), [EDIT_ONE_AGAIN])
    assert note is not None
    assert "a.py (edited, +1 -1)" in note
