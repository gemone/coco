"""The terminal front's presentation manifest.

Views, labels, key hints and status-bar composition are owned here, on the UI
side; resource definitions carry data and behaviour only. The kind tables both
fronts share live in :mod:`coco.agent.presentation`; this module adds the
TUI-only views and builds the manifest.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any

from coco.agent.presentation import (
    COMMON_ACTIONS,
    COMMON_VIEWS,
    PresentationManifest,
    ViewSpec,
)


def _v(name: str, surface: str, component: str, **config: Any) -> ViewSpec:
    return ViewSpec(
        name=name,
        surface=surface,  # type: ignore[arg-type]
        component=component,  # type: ignore[arg-type]
        config=MappingProxyType(config),
    )


#: The terminal front's extra views beyond the shared declarations.
_TUI_VIEWS: dict[str, tuple[ViewSpec, ...]] = {
    "ToolCall": (
        _v(
            "inspector",
            "inspector",
            "inspector",
            title="{status.headline}",
            fields=(
                {"label": "tool", "bind": "{spec.tool}", "format": "plain"},
                {"label": "call", "bind": "{spec.call}", "format": "plain"},
                {"label": "detail", "bind": "{status.detail}", "format": "plain"},
                {
                    "label": "body",
                    "bind": "{status.body}",
                    "format": "code",
                    "syntax": "{status.syntax}",
                },
            ),
            tables=(),
        ),
    ),
}

TUI_MANIFEST = PresentationManifest(
    views=MappingProxyType(
        {
            **COMMON_VIEWS,
            **{
                kind: COMMON_VIEWS.get(kind, ()) + views
                for kind, views in _TUI_VIEWS.items()
            },
        }
    ),
    actions=MappingProxyType(
        {kind: MappingProxyType(dict(table)) for kind, table in COMMON_ACTIONS.items()}
    ),
)

__all__ = ["TUI_MANIFEST"]
