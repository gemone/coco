"""The display vocabulary: node primitives and capability negotiation.

The contract surface keeps only the shared node vocabulary (``UiRole``,
``UiTone``, ``UiNode`` types) and the capability primitives fronts use to
negotiate them. The old panel, tool-view, gate and console contracts have
retired: plugins describe state as resources and fronts render projected
views.
"""

from dataclasses import FrozenInstanceError, fields
from typing import get_args

import coco.api as api
import coco.api.front as front
import coco.api.ui as ui
import pytest
from coco.api import (
    UiCapabilities,
    UiCode,
    UiDiff,
    UiImage,
    UiNode,
    UiRole,
    UiText,
    UiTone,
    adapt_nodes,
    node_fallback,
    node_kind,
)


def test_node_kinds_name_the_capability_each_node_needs():
    assert node_kind(UiText("plain")) == "text"
    assert node_kind(UiText("rich", format="markdown")) == "markdown"
    assert node_kind(UiCode("x = 1", "python")) == "code"
    assert node_kind(UiDiff("+added")) == "diff"
    assert node_kind(UiImage("diagram.png", "a diagram")) == "image"
    assert node_kind(object()) == "unknown"


def test_every_node_carries_a_plain_text_fallback():
    assert node_fallback(UiText("hello")) == "hello"
    assert node_fallback(UiCode("print(1)")) == "print(1)"
    assert node_fallback(UiDiff("+a\n-b")) == "+a\n-b"
    assert node_fallback(UiDiff("", path="a.py")) == "a.py"
    assert node_fallback(UiImage("a.png", "alt text")) == "alt text"
    assert node_fallback(UiImage("a.png", "")) == "[image: a.png]"
    assert node_fallback(42) == "42"

    class Custom:
        def fallback(self) -> str:
            return "custom fallback"

    class Broken:
        def fallback(self) -> str:
            raise RuntimeError("broken")

        def __str__(self) -> str:
            return "broken text"

    assert node_fallback(Custom()) == "custom fallback"
    assert node_fallback(Broken()) == "broken text"


def test_capabilities_default_to_text_only_and_negotiate_by_node_kind():
    caps = UiCapabilities(front="tui")
    assert caps.nodes == frozenset({"text"})
    assert caps.mouse is False
    assert caps.modal is False
    assert caps.supports(UiText("plain"))
    assert not caps.supports(UiText("rich", format="markdown"))
    assert not caps.supports(UiCode("x"))
    assert not caps.supports(UiDiff("+a"))
    assert not caps.supports(UiImage("a.png", "alt"))
    assert not caps.supports(object())


def test_adapt_nodes_keeps_supported_nodes_and_degrades_the_rest():
    caps = UiCapabilities(front="gui", nodes=frozenset({"text", "code", "diff"}), mouse=True)
    unknown = object()
    nodes = (
        UiText("kept"),
        UiText("rich text", format="markdown", tone="warning"),
        UiCode("x = 1", "python"),
        UiDiff("+added", "a.py"),
        UiImage("a.png", "alt text"),
        unknown,
    )
    adapted = adapt_nodes(nodes, caps)
    assert adapted == (
        UiText("kept"),
        UiText("rich text", tone="warning"),
        UiCode("x = 1", "python"),
        UiDiff("+added", "a.py"),
        UiText("alt text"),
        UiText(str(unknown)),
    )
    assert all(isinstance(node, (UiText, UiCode, UiDiff, UiImage)) for node in adapted)


def test_adapt_nodes_uses_a_custom_fallback_and_drops_its_unknown_tone():
    class Custom:
        tone = "error"

        def fallback(self) -> str:
            return "plain text"

    adapted = adapt_nodes((Custom(),), UiCapabilities(front="outsider"))
    assert adapted == (UiText("plain text"),)


def test_the_shared_vocabularies_are_closed_sets():
    assert set(get_args(UiRole)) == {
        "prompt",
        "agent",
        "thinking",
        "tool",
        "notice",
        "error",
        "change",
        "review",
        "status",
        "approval",
    }
    assert set(get_args(UiTone)) == {
        "neutral",
        "accent",
        "success",
        "warning",
        "error",
        "muted",
    }
    assert get_args(UiNode) == (UiText, UiCode, UiDiff, UiImage)


def test_the_nodes_and_capabilities_are_frozen():
    node = UiText("hello")
    name = "text"
    with pytest.raises(FrozenInstanceError):
        setattr(node, name, "other")
    caps = UiCapabilities(front="tui")
    name = "front"
    with pytest.raises(FrozenInstanceError):
        setattr(caps, name, "gui")


def test_the_retired_presentation_contracts_are_gone():
    retired = (
        "Console",
        "Gate",
        "Panel",
        "PanelAction",
        "PanelField",
        "PanelFront",
        "PanelHost",
        "PanelOption",
        "PanelPlugin",
        "PanelRequest",
        "PanelSpec",
        "PanelView",
        "ToolView",
        "UiPlugin",
        "UiSpec",
        "tool_view_nodes",
    )
    for name in retired:
        assert not hasattr(api, name), f"coco.api still exports {name}"
        assert not hasattr(ui, name), f"coco.api.ui still defines {name}"
    assert not hasattr(front, "PanelRequest")
    assert "open_panel" not in {field.name for field in fields(front.FrontSnapshot)}
    assert "panel" not in {method for method in dir(front.RuntimePort) if not method.startswith("_")}
    assert "panel" not in {method for method in dir(front.FrontPort) if not method.startswith("_")}


def test_the_retained_display_primitives_are_exported():
    retained = (
        "UiCapabilities",
        "UiCode",
        "UiDiff",
        "UiImage",
        "UiNode",
        "UiRole",
        "UiText",
        "UiTone",
        "adapt_nodes",
        "node_fallback",
        "node_kind",
    )
    for name in retained:
        assert getattr(api, name) is getattr(ui, name)
