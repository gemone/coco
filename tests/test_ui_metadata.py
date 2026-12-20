"""UI metadata: node fallback, capability negotiation, action labels."""

from __future__ import annotations

import pytest
from coco.agent import present
from coco.agent.tui_render import TUI_CAPABILITIES, render_tool_body
from coco.api.ui import (
    PanelAction,
    ToolView,
    UiCapabilities,
    UiCode,
    UiDiff,
    UiImage,
    UiText,
    adapt_nodes,
    node_fallback,
    node_kind,
    tool_view_nodes,
)


def test_tool_view_legacy_body_normalizes_by_syntax():
    plain = ToolView(headline="x", body="hello")
    assert tool_view_nodes(plain, TUI_CAPABILITIES) == (UiText("hello"),)

    code = ToolView(headline="x", body="print(1)", syntax="python")
    assert node_kind(tool_view_nodes(code, TUI_CAPABILITIES)[0]) == "code"

    diff = ToolView(headline="x", body="--- a\n+++ b", syntax="diff")
    assert node_kind(tool_view_nodes(diff, TUI_CAPABILITIES)[0]) == "diff"


def test_content_nodes_win_over_legacy_body():
    view = ToolView(
        headline="shot",
        body="fallback",
        content=(UiImage(path="/tmp/shot.png", alt="page screenshot"), UiText("ok")),
    )
    gui = UiCapabilities(front="gui", nodes=frozenset({"text", "image"}))
    assert tool_view_nodes(view, gui)[0] == UiImage("/tmp/shot.png", "page screenshot")

    tui_nodes = tool_view_nodes(view, TUI_CAPABILITIES)
    assert tui_nodes[0] == UiText("page screenshot")


def test_unknown_nodes_degrade_to_fallback_text():
    strange = object()

    class Custom:
        def fallback(self) -> str:
            return "custom fallback"

    assert node_kind(strange) == "unknown"
    assert node_fallback(Custom()) == "custom fallback"
    adapted = adapt_nodes((strange, Custom()), TUI_CAPABILITIES)
    assert adapted == (UiText(str(strange)), UiText("custom fallback"))


def test_markdown_node_degrades_when_front_lacks_markdown():
    node = UiText("**bold**", format="markdown")
    text_only = UiCapabilities(front="ascii", nodes=frozenset({"text"}))
    assert adapt_nodes((node,), text_only) == (UiText("**bold**"),)
    assert adapt_nodes((node,), UiCapabilities(front="md", nodes=frozenset({"markdown"}))) == (node,)


def test_panel_action_label_gets_host_key_hint():
    action = PanelAction("allow", "allow", "approve", tone="success")
    assert present.action_label(action, {"approve": "y"}) == "allow (y)"
    explicit = PanelAction("allow", "allow (y)", "approve")
    assert present.action_label(explicit, {"approve": "z"}) == "allow (y)"
    assert present.action_label(PanelAction("go", "go"), {"approve": "y"}) == "go"


def test_tui_adapter_renders_nodes_and_falls_back_image():
    rendered = render_tool_body(
        ToolView(headline="x", content=(UiImage("missing.png", "missing alt"), UiText("plain")))
        , muted="dim"
    )
    assert rendered is not None
    assert len(rendered) == 2
    assert rendered[0].plain == "  │ missing alt"
    assert rendered[1].plain == "  │ plain"
    code = render_tool_body(ToolView(headline="x", content=(UiCode("x=1", "python"),)))
    assert code is not None and type(code[0]).__name__ == "Syntax"
    diff = render_tool_body(ToolView(headline="x", content=(UiDiff("--- a\n+++ b"),)))
    assert diff is not None and type(diff[0]).__name__ == "Syntax"


def test_gui_adapter_renders_code_diff_and_image_controls():
    ft = pytest.importorskip("flet")
    from coco.flet import render

    assert render.GUI_CAPABILITIES.supports(UiImage("a.png", "alt"))
    assert isinstance(render.node_control(UiCode("print(1)", "python")), ft.Container)
    assert isinstance(render.node_control(UiDiff("--- a\n+++ b", "a.txt")), ft.Container)
    image = render.node_control(UiImage("/missing.png", "a screenshot"))
    assert isinstance(image, ft.Container)
    view = ToolView(headline="x", content=(UiCode("x=1"),))
    controls = render.tool_body_controls(view)
    assert controls is not None and len(controls) == 1
