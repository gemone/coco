"""The Flet front's presentation manifest.

Views, labels, key hints and status-bar composition are owned here, on the UI
side; resource definitions carry data and behaviour only. The kind tables both
fronts share live in :mod:`coco.agent.presentation`; this module builds the
Flet manifest over them.
"""

from __future__ import annotations

from types import MappingProxyType

from coco.agent.presentation import (
    COMMON_ACTIONS,
    COMMON_VIEWS,
    PresentationManifest,
)

FLET_MANIFEST = PresentationManifest(
    views=MappingProxyType(dict(COMMON_VIEWS)),
    actions=MappingProxyType(
        {kind: MappingProxyType(dict(table)) for kind, table in COMMON_ACTIONS.items()}
    ),
)

__all__ = ["FLET_MANIFEST"]
