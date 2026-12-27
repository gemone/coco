"""UI metadata rendering: generic TUI renderers, node degradation and hints."""

from __future__ import annotations

from collections.abc import Mapping

import pytest
from rich.text import Text

from coco.agent import present
from coco.agent.front_kernel import action_hint
from coco.agent.presentation import ProjectedView
from coco.agent.tui_render import (
    format_value,
    list_rows,
    plain_text,
    render_bar,
    render_body,
    render_detail,
    render_form,
    render_inbox,
    render_inline,
    render_inspector,
    render_list,
    render_status,
    render_view,
)


def _view(component: str, surface: str, data: Mapping[str, object], **extra: object) -> ProjectedView:
    return ProjectedView(
        kind="p/K",
        view="v",
        surface=surface,  # type: ignore[arg-type]
        component=component,  # type: ignore[arg-type]
        namespace="ns",
        name="n",
        title="title",
        data=dict(data),
        **extra,  # type: ignore[arg-type]
    )


def test_render_body_formats_plain_diff_and_code():
    from rich.console import Group

    assert "hello" in plain_text(Group(*render_body("hello", "plain")))
    diff = plain_text(Group(*render_body("+a\n-b", "diff")))
    assert "+a" in diff and "-b" in diff
    code = plain_text(Group(*render_body("x = 1", "code", syntax="python")))
    assert "x = 1" in code
    diff_by_syntax = plain_text(Group(*render_body("+a\n-b", "code", syntax="diff")))
    assert "+a" in diff_by_syntax and "-b" in diff_by_syntax
    markdown = plain_text(Group(*render_body("# title", "markdown")))
    assert "title" in markdown


def test_format_value_closed_formats():
    assert format_value(1024, "bytes") == "1.0 KB"
    assert format_value(1500, "tokens") == "1.5k"
    assert format_value(1.5, "duration") == "1.5s"
    assert format_value(65, "duration") == "1:05"
    assert format_value(True, "plain") == "true"
    assert format_value({"a": 1}, "plain") == '{"a": 1}'


def test_action_hint_uses_keymap_chord_and_avoids_double_hint():
    action = {"name": "allow", "label": "allow", "key": "approve"}
    assert action_hint(action, {"approve": "y"}) == "allow (y)"
    assert action_hint(action, {}) == "allow"
    assert action_hint({"label": "allow (y)", "key": "approve"}, {"approve": "y"}) == "allow (y)"


def test_ui_metadata_action_label_still_accepts_generic_actions():
    assert present.action_label({"label": "allow", "key": "approve"}, {"approve": "y"}) == "allow (y)"
    assert present.action_label({"label": "go"}, {"approve": "y"}) == "go"


def test_file_change_ignores_auto_review_refusal_wrappers():
    for result in (
        "(auto-review denied: too dangerous)",
        "(auto-review escalated: write_file needs approval and no UI is attached)",
        "(auto-review unavailable: boom)",
        "(denied: write_file)",
    ):
        detail = {"tool": "write_file", "args": '{"path": "f.txt"}', "result": f"{result}\n+hello"}
        assert present.file_change(detail) is None
    assert (
        present.file_change(
            {
                "tool": "write_file",
                "args": '{"path": "f.txt"}',
                "result": "created f.txt (1 lines, 5 bytes)\n+hello",
            }
        )
        is not None
    )


def test_list_rows_filter_locally_and_mark_current():
    view = _view(
        "list",
        "overlay",
        {
            "title": "models",
            "columns": (
                {"label": "name", "bind": "{spec.name}", "format": "plain"},
                {"label": "id", "bind": "{spec.wire_id}", "format": "plain"},
            ),
            "rows": (
                {
                    "namespace": "",
                    "name": "a/fast",
                    "uid": "u1",
                    "current": True,
                    "cells": (
                        {"value": "fast", "format": "plain"},
                        {"value": "echo-1", "format": "plain"},
                    ),
                },
                {
                    "namespace": "",
                    "name": "a/slow",
                    "uid": "u2",
                    "current": False,
                    "cells": (
                        {"value": "slow", "format": "plain"},
                        {"value": "echo-2", "format": "plain"},
                    ),
                },
            ),
            "empty": "none",
        },
    )
    rows = list_rows(view)
    assert [row.name for row in rows] == ["a/fast", "a/slow"]
    assert rows[0].current is True
    assert [row.name for row in list_rows(view, "echo-2")] == ["a/slow"]
    table = render_list(view)
    assert table is not None


def test_form_detail_bar_status_inspector_inbox_renderers():
    keys = {"approve": "y", "refuse": "n", "always": "a"}
    form = _view(
        "form",
        "overlay",
        {
            "title": "add",
            "body": "",
            "fields": (
                {"name": "name", "label": "name", "required": True, "secret": False},
                {"name": "key", "label": "key", "required": False, "secret": True},
            ),
            "submit_action": {"name": "add", "label": "add", "key": "approve", "tone": "accent"},
        },
    )
    assert render_form(form, keys=keys) is not None
    assert render_form(form, keys=keys, values={"name": "x"}, error="bad") is not None
    bar = _view(
        "bar",
        "bar",
        {
            "question": "write file?",
            "body": "",
            "actions": (
                {"name": "allow", "label": "allow", "key": "approve", "tone": "success"},
                {"name": "deny", "label": "deny", "key": "refuse", "tone": "error"},
            ),
        },
    )
    rendered_bar = render_bar(bar, keys=keys)
    assert "write file?" in plain_text(rendered_bar)
    assert render_view(bar, keys=keys) is not None
    detail = _view(
        "detail",
        "inspector",
        {
            "title": "usage",
            "sections": (
                {
                    "title": "tokens",
                    "fields": ({"label": "input", "value": 10, "format": "tokens", "tone": "muted"},),
                },
            ),
        },
    )
    assert "usage" in plain_text(render_detail(detail))
    status = _view(
        "status",
        "status",
        {"label": "state", "value": "running", "tone": "accent", "slot": "segment", "order": 1},
    )
    assert str(render_status(status)) == "state running"
    inspector = _view(
        "inspector",
        "inspector",
        {
            "title": "t",
            "fields": ({"label": "a", "value": "b", "format": "plain", "tone": "neutral"},),
            "tables": ("row",),
            "nodes": (),
        },
    )
    assert "a: b" in plain_text(render_inspector(inspector))
    inbox = _view(
        "inbox",
        "inbox",
        {
            "category": "decision",
            "title": "approval",
            "summary": "question",
            "detail": "question",
            "actions": ({"name": "allow", "label": "allow", "key": "approve", "tone": "success"},),
        },
    )
    assert "decision: approval" in plain_text(render_inbox(inbox, keys=keys))
    inline = _view(
        "inline",
        "inline",
        {
            "role": "tool",
            "tone": "neutral",
            "headline": "read a.py",
            "meta": "ok",
            "detail": "",
            "body": (),
            "failed": False,
            "duration": 0.5,
            "syntax": "text",
        },
    )
    assert "read a.py" in plain_text(render_inline(inline))
