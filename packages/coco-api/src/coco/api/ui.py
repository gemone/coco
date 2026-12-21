"""The shared display vocabulary: node primitives and capability negotiation.

A front renders the structured nodes its :class:`UiCapabilities` support and
degrades every other node to its plain-text fallback, keeping the semantic
tone. The vocabulary is data: plugins never choose a glyph or widget, and the
display is never authoritative -- the result text is what the model reads,
what the ledger keeps and what an export carries.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

#: The semantic identity of a UI element. Fronts map a role to their own
#: glyph, icon, placement and surface; plugins never choose a glyph or widget.
UiRole = Literal[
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
]

#: The semantic tone of a UI element. Fronts map a tone to color and weight;
#: without color the glyph and text still carry the meaning.
UiTone = Literal["neutral", "accent", "success", "warning", "error", "muted"]

NodeFormat = Literal["plain", "markdown"]


@dataclass(frozen=True, slots=True)
class UiText:
    """A run of prose: plain or Markdown, with a semantic tone."""

    text: str
    format: NodeFormat = "plain"
    tone: UiTone = "neutral"

    def fallback(self) -> str:
        return self.text


@dataclass(frozen=True, slots=True)
class UiCode:
    """A code or output block; ``language`` is a syntax-highlighting hint."""

    text: str
    language: str = ""

    def fallback(self) -> str:
        return self.text


@dataclass(frozen=True, slots=True)
class UiDiff:
    """A unified diff; fronts color its lines and offer the patch to copy."""

    patch: str
    path: str = ""

    def fallback(self) -> str:
        return self.patch or self.path


@dataclass(frozen=True, slots=True)
class UiImage:
    """A local image; ``alt`` is the required plain-text fallback."""

    path: str
    alt: str
    mime: str = ""

    def fallback(self) -> str:
        return self.alt or f"[image: {self.path}]"


#: A structured content unit. Each node carries a plain-text fallback; a front
#: renders the nodes its capabilities support and degrades the rest.
UiNode = UiText | UiCode | UiDiff | UiImage


def node_kind(node: object) -> str:
    """The capability name a node needs: text / markdown / code / diff / image."""
    if isinstance(node, UiText):
        return "markdown" if node.format == "markdown" else "text"
    if isinstance(node, UiCode):
        return "code"
    if isinstance(node, UiDiff):
        return "diff"
    if isinstance(node, UiImage):
        return "image"
    return "unknown"


def node_fallback(node: object) -> str:
    """The plain-text fallback of a node; unknown values render as their repr."""
    if isinstance(node, (UiText, UiCode, UiDiff, UiImage)):
        return node.fallback()
    fallback = getattr(node, "fallback", None)
    if callable(fallback):
        try:
            return str(fallback())
        except Exception:  # a broken custom node still needs a safe fallback
            pass
    return str(node)


@dataclass(frozen=True, slots=True)
class UiCapabilities:
    """What a front can render. The shared host negotiates nodes against it."""

    #: The front's identifier: ``tui``, ``gui``, or a third-party front's name.
    front: str

    #: The node kinds the adapter supports: text, markdown, code, diff, image.
    nodes: frozenset[str] = frozenset({"text"})

    #: Whether the front accepts pointer interaction and modal surfaces.
    mouse: bool = False
    modal: bool = False

    def supports(self, node: object) -> bool:
        return node_kind(node) in self.nodes


def adapt_nodes(nodes: Iterable[object], capabilities: UiCapabilities) -> tuple[UiNode, ...]:
    """Keep nodes the front supports; degrade every other node to its fallback."""
    adapted: list[UiNode] = []
    for node in nodes:
        if capabilities.supports(node) and isinstance(node, (UiText, UiCode, UiDiff, UiImage)):
            adapted.append(node)
            continue
        tone: UiTone = node.tone if isinstance(node, UiText) else "neutral"
        adapted.append(UiText(node_fallback(node), tone=tone))
    return tuple(adapted)
