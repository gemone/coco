"""Workspace pane and tab model for the Flet workbench.

A workspace is a tree of panes.  Every pane owns an ordered tab list with a
single active tab; session and file tabs are first-class citizens that can be
reordered, moved between panes and used to split a pane on any edge.  The
model is UI independent so the renderer can rebuild controls without losing
tab order, focus, selection or split ratios.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import PurePath
from typing import Any, Literal, cast

Axis = Literal["horizontal", "vertical"]
TabKind = Literal["session", "file"]
DropEdge = Literal["left", "right", "top", "bottom", "center"]

_SESSION_PANE_ID = "pane-session"
_EDGES = ("left", "right", "top", "bottom", "center")
_MIN_RATIO = 0.12


@dataclass
class Tab:
    """A first-class pane tab: either a conversation or a file."""

    id: str
    kind: TabKind
    ref: str
    title: str = ""

    @classmethod
    def for_file(cls, path: str, title: str = "") -> Tab:
        return cls(
            id=f"file:{path}",
            kind="file",
            ref=path,
            title=title or PurePath(path).name,
        )

    @classmethod
    def for_session(cls, runtime: str, title: str = "") -> Tab:
        return cls(
            id=f"session:{runtime}",
            kind="session",
            ref=runtime,
            title=title or runtime,
        )


@dataclass
class Pane:
    """A tabbed pane; ``kind`` is a rendering hint, not a hard restriction."""

    id: str
    kind: str = "mixed"
    tabs: list[Tab] = field(default_factory=list)
    active_tab_id: str | None = None

    def find(self, kind: TabKind, ref: str) -> Tab | None:
        for tab in self.tabs:
            if tab.kind == kind and tab.ref == ref:
                return tab
        return None

    def tab(self, tab_id: str) -> Tab | None:
        for tab in self.tabs:
            if tab.id == tab_id:
                return tab
        return None

    def active(self) -> Tab | None:
        if self.active_tab_id is None:
            return None
        return self.tab(self.active_tab_id)

    def add(self, tab: Tab, index: int | None = None, *, activate: bool = True) -> Tab:
        if index is None or index < 0 or index > len(self.tabs):
            self.tabs.append(tab)
        else:
            self.tabs.insert(index, tab)
        if activate or self.active_tab_id is None:
            self.active_tab_id = tab.id
        return tab

    def activate(self, tab_id: str) -> bool:
        if self.tab(tab_id) is None:
            return False
        self.active_tab_id = tab_id
        return True

    def remove(self, tab_id: str) -> Tab | None:
        for index, tab in enumerate(self.tabs):
            if tab.id != tab_id:
                continue
            removed = self.tabs.pop(index)
            if self.active_tab_id == tab_id:
                if self.tabs:
                    self.active_tab_id = self.tabs[min(index, len(self.tabs) - 1)].id
                else:
                    self.active_tab_id = None
            return removed
        return None

    def replace_tabs(self, tabs: list[Tab], active: str | None = None) -> None:
        self.tabs = list(tabs)
        ids = {tab.id for tab in self.tabs}
        if active is not None and active in ids:
            self.active_tab_id = active
        elif self.tabs:
            self.active_tab_id = self.tabs[0].id
        else:
            self.active_tab_id = None


@dataclass
class SplitNode:
    """A recursive horizontal/vertical split with relative child ratios."""

    id: str
    axis: Axis = "horizontal"
    children: list[Pane | SplitNode] = field(default_factory=list)
    ratios: list[float] = field(default_factory=list)


Node = Pane | SplitNode


@dataclass
class Workspace:
    """Pane tree plus the currently focused pane."""

    root: Node = field(
        default_factory=lambda: Pane(id=_SESSION_PANE_ID, kind="session")
    )
    focused_pane_id: str = _SESSION_PANE_ID
    _counter: int = 0

    # -- lookup ------------------------------------------------------------

    def _next_id(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}-{self._counter}"

    def panes(self) -> list[Pane]:
        out: list[Pane] = []

        def walk(node: Node) -> None:
            if isinstance(node, Pane):
                out.append(node)
                return
            for child in node.children:
                walk(child)

        walk(self.root)
        return out

    def pane(self, pane_id: str) -> Pane | None:
        for item in self.panes():
            if item.id == pane_id:
                return item
        return None

    def split(self, node_id: str) -> SplitNode | None:
        def walk(node: Node) -> SplitNode | None:
            if isinstance(node, SplitNode):
                if node.id == node_id:
                    return node
                for child in node.children:
                    found = walk(child)
                    if found is not None:
                        return found
            return None

        return walk(self.root)

    def focused_pane(self) -> Pane | None:
        pane = self.pane(self.focused_pane_id)
        if pane is not None:
            return pane
        panes = self.panes()
        return panes[0] if panes else None

    def panes_of_kind(self, kind: str) -> list[Pane]:
        return [pane for pane in self.panes() if pane.kind == kind]

    def session_pane(self) -> Pane | None:
        matches = self.panes_of_kind("session")
        return matches[0] if matches else None

    def code_pane(self) -> Pane | None:
        matches = self.panes_of_kind("code")
        return matches[0] if matches else None

    def find(self, kind: TabKind, ref: str) -> tuple[Pane, Tab] | None:
        for pane in self.panes():
            tab = pane.find(kind, ref)
            if tab is not None:
                return pane, tab
        return None

    def _locate_tab(self, tab_id: str) -> tuple[Pane, Tab, int] | None:
        for pane in self.panes():
            for index, tab in enumerate(pane.tabs):
                if tab.id == tab_id:
                    return pane, tab, index
        return None

    def focus(self, pane_id: str) -> bool:
        if self.pane(pane_id) is None:
            return False
        self.focused_pane_id = pane_id
        return True

    def pane_ratio(self, pane_id: str) -> float | None:
        if not isinstance(self.root, SplitNode):
            return None
        for child, ratio in zip(self.root.children, self.root.ratios, strict=False):
            if isinstance(child, Pane) and child.id == pane_id:
                return ratio
        return None

    def _parent_of_pane(self, pane_id: str) -> tuple[SplitNode, int] | None:
        def walk(node: Node, parent: SplitNode | None, index: int) -> tuple[SplitNode, int] | None:
            if isinstance(node, Pane):
                if node.id == pane_id and parent is not None:
                    return parent, index
                return None
            for pos, child in enumerate(node.children):
                found = walk(child, node, pos)
                if found is not None:
                    return found
            return None

        return walk(self.root, None, 0)

    # -- pane tree ---------------------------------------------------------

    def ensure_session_pane(self) -> Pane:
        existing = self.session_pane()
        if existing is not None:
            return existing
        pane = Pane(id=self._next_id("session"), kind="session")
        if isinstance(self.root, Pane):
            if self.root.tabs:
                self.root = SplitNode(
                    id=self._next_id("split"),
                    axis="horizontal",
                    children=[pane, self.root],
                    ratios=[0.45, 0.55],
                )
            else:
                self.root = pane
        else:
            self.root.children.insert(0, pane)
            self.root.ratios.insert(0, 0.4)
            total = sum(self.root.ratios) or 1.0
            self.root.ratios = [ratio / total for ratio in self.root.ratios]
        return pane

    def ensure_code_pane(self) -> Pane:
        existing = self.code_pane()
        if existing is not None:
            return existing
        code = Pane(id=self._next_id("code"), kind="code")
        session = self.session_pane()
        if session is None:
            session = self.ensure_session_pane()
        if isinstance(self.root, Pane) and self.root.id == session.id:
            self.root = SplitNode(
                id=self._next_id("split"),
                axis="horizontal",
                children=[session, code],
                ratios=[0.55, 0.45],
            )
            return code
        self.root = SplitNode(
            id=self._next_id("split"),
            axis="horizontal",
            children=[self.root, code],
            ratios=[0.55, 0.45],
        )
        return code

    def collapse_if_empty(self, pane_id: str) -> bool:
        pane = self.pane(pane_id)
        if pane is None or pane.tabs:
            return False
        removed = self._remove_pane(pane_id)
        if removed:
            focused = self.focused_pane()
            if focused is not None:
                self.focused_pane_id = focused.id
        return removed

    def _remove_pane(self, pane_id: str) -> bool:
        def prune(node: Node) -> Node | None:
            if isinstance(node, Pane):
                return None if node.id == pane_id else node
            children: list[Node] = []
            ratios: list[float] = []
            fallback = 1.0 / max(1, len(node.children))
            for index, child in enumerate(node.children):
                ratio = node.ratios[index] if index < len(node.ratios) else fallback
                pruned = prune(child)
                if pruned is None:
                    continue
                children.append(pruned)
                ratios.append(ratio)
            if not children:
                return None
            if len(children) == 1:
                return children[0]
            total = sum(ratios) or float(len(children))
            node.children = children
            node.ratios = [ratio / total for ratio in ratios]
            return node

        result = prune(self.root)
        if result is None:
            return False
        self.root = result
        return True

    def split_with_pane(self, target_pane_id: str, new_pane: Pane, edge: str) -> bool:
        """Insert ``new_pane`` on one side of ``target_pane_id``."""
        if edge == "center" or edge not in _EDGES:
            return False
        target = self.pane(target_pane_id)
        if target is None:
            return False
        axis: Axis = "horizontal" if edge in ("left", "right") else "vertical"
        before = edge in ("left", "top")
        located = self._parent_of_pane(target_pane_id)
        if located is None:
            if not isinstance(self.root, Pane) or self.root.id != target_pane_id:
                return False
            children: list[Node] = [new_pane, target] if before else [target, new_pane]
            self.root = SplitNode(
                id=self._next_id("split"),
                axis=axis,
                children=children,
                ratios=[0.5, 0.5],
            )
            return True
        parent, index = located
        fallback = 1.0 / max(1, len(parent.children))
        ratio = parent.ratios[index] if index < len(parent.ratios) else fallback
        if parent.axis == axis:
            half = ratio / 2.0
            if before:
                parent.children.insert(index, new_pane)
                parent.ratios.insert(index, half)
                parent.ratios[index + 1] = half
            else:
                parent.children.insert(index + 1, new_pane)
                parent.ratios[index] = half
                parent.ratios.insert(index + 1, half)
            return True
        wrapper = SplitNode(
            id=self._next_id("split"),
            axis=axis,
            children=[new_pane, target] if before else [target, new_pane],
            ratios=[0.5, 0.5],
        )
        parent.children[index] = wrapper
        return True

    def adjust_split(
        self,
        node_id: str,
        index: int,
        delta: float,
        *,
        min_ratio: float = _MIN_RATIO,
    ) -> bool:
        """Shift a splitter by a normalized delta, clamped for both children."""
        node = self.split(node_id)
        if node is None or index < 0 or index + 1 >= len(node.ratios):
            return False
        first = node.ratios[index]
        second = node.ratios[index + 1]
        total = first + second
        if total <= 0:
            return False
        low = min_ratio * total
        high = (1.0 - min_ratio) * total
        updated = max(low, min(high, first + delta))
        if abs(updated - first) < 1e-6:
            return False
        node.ratios[index] = updated
        node.ratios[index + 1] = total - updated
        return True

    # -- tabs --------------------------------------------------------------

    def active_file(self) -> str | None:
        focused = self.focused_pane()
        if focused is not None:
            active = focused.active()
            if active is not None and active.kind == "file":
                return active.ref
        for pane in self.panes():
            active = pane.active()
            if active is not None and active.kind == "file":
                return active.ref
        return None

    def open_files(self) -> list[str]:
        return [
            tab.ref
            for pane in self.panes()
            for tab in pane.tabs
            if tab.kind == "file"
        ]

    def open_file(self, path: str, title: str = "") -> tuple[Tab, bool]:
        found = self.find("file", path)
        if found is not None:
            pane, tab = found
            pane.activate(tab.id)
            self.focused_pane_id = pane.id
            return tab, False
        pane = self.ensure_code_pane()
        tab = Tab.for_file(path, title)
        pane.add(tab)
        self.focused_pane_id = pane.id
        return tab, True

    def activate_file(self, path: str) -> bool:
        found = self.find("file", path)
        if found is None:
            return False
        pane, tab = found
        pane.activate(tab.id)
        self.focused_pane_id = pane.id
        return True

    def close_file(self, path: str) -> bool:
        found = self.find("file", path)
        if found is None:
            return False
        pane, tab = found
        pane.remove(tab.id)
        self.collapse_if_empty(pane.id)
        return True

    def set_open_files(self, paths: list[str], active: str | None = None) -> None:
        """Rebuild file tabs after a bulk open-path change."""
        for pane in self.panes():
            pane.tabs = [tab for tab in pane.tabs if tab.kind != "file"]
            if pane.active_tab_id is not None and pane.active_tab_id not in {
                tab.id for tab in pane.tabs
            }:
                pane.active_tab_id = pane.tabs[0].id if pane.tabs else None
        for pane in list(self.panes()):
            if not pane.tabs:
                self.collapse_if_empty(pane.id)
        if not paths:
            return
        pane = self.ensure_code_pane()
        existing = {tab.kind + ":" + tab.ref: tab for tab in pane.tabs}
        tabs: list[Tab] = []
        for path in paths:
            tab = existing.get(f"file:{path}") or Tab.for_file(path)
            tabs.append(tab)
        active_id = f"file:{active}" if active in paths else None
        pane.tabs = [tab for tab in pane.tabs if tab.kind != "file"] + tabs
        ids = {tab.id for tab in pane.tabs}
        if active_id is not None and active_id in ids:
            pane.active_tab_id = active_id
        elif pane.active_tab_id is None and pane.tabs:
            pane.active_tab_id = pane.tabs[0].id

    def remap_files(
        self,
        mapping: Callable[[str], str],
        *,
        active: str | None = None,
        focus_active: bool = False,
    ) -> None:
        """Rename open file paths in place, preserving pane layout."""
        for pane in self.panes():
            for tab in pane.tabs:
                if tab.kind != "file":
                    continue
                updated = mapping(tab.ref)
                if updated == tab.ref:
                    continue
                old_id = tab.id
                tab.ref = updated
                tab.id = f"file:{updated}"
                tab.title = PurePath(updated).name
                if pane.active_tab_id == old_id:
                    pane.active_tab_id = tab.id
        if active is not None:
            found = self.find("file", active)
            if found is not None:
                pane, tab = found
                pane.activate(tab.id)
                if focus_active:
                    self.focused_pane_id = pane.id

    def open_session(self, runtime: str, title: str = "") -> Tab:
        found = self.find("session", runtime)
        if found is not None:
            pane, tab = found
            pane.activate(tab.id)
            self.focused_pane_id = pane.id
            return tab
        pane = self.ensure_session_pane()
        tab = Tab.for_session(runtime, title)
        pane.add(tab)
        self.focused_pane_id = pane.id
        return tab

    def sync_sessions(
        self,
        runtimes: list[str],
        active: str | None,
        titles: dict[str, str] | None = None,
    ) -> None:
        """Mirror visible runtimes across session tabs without moving panes."""
        labels = titles or {}
        visible = list(runtimes)
        visible_set = set(visible)
        for pane in list(self.panes()):
            kept: list[Tab] = []
            for tab in pane.tabs:
                if tab.kind == "session":
                    if tab.ref not in visible_set:
                        continue
                    tab.title = labels.get(tab.ref, tab.title)
                kept.append(tab)
            pane.tabs = kept
            if pane.active_tab_id is not None and pane.active_tab_id not in {
                tab.id for tab in kept
            }:
                pane.active_tab_id = kept[0].id if kept else None
        for runtime in visible:
            if self.find("session", runtime) is not None:
                continue
            pane = self.ensure_session_pane()
            pane.add(Tab.for_session(runtime, labels.get(runtime, "")), activate=False)
        if active is not None and active in visible_set:
            found = self.find("session", active)
            if found is not None:
                pane, tab = found
                current = pane.active()
                if pane.kind == "session" or current is None or current.kind == "session":
                    pane.active_tab_id = tab.id
        for pane in list(self.panes()):
            if not pane.tabs and len(self.panes()) > 1:
                self.collapse_if_empty(pane.id)
        if self.focused_pane() is None:
            panes = self.panes()
            if panes:
                self.focused_pane_id = panes[0].id

    # -- persistence -------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        """A JSON/YAML-safe description of the pane tree and open tabs."""
        def encode(node: Node) -> dict[str, Any]:
            if isinstance(node, Pane):
                return {
                    "type": "pane",
                    "id": node.id,
                    "kind": node.kind,
                    "active": node.active_tab_id,
                    "tabs": [
                        {"kind": tab.kind, "ref": tab.ref} for tab in node.tabs
                    ],
                }
            return {
                "type": "split",
                "id": node.id,
                "axis": node.axis,
                "ratios": list(node.ratios),
                "children": [encode(child) for child in node.children],
            }

        return {"root": encode(self.root), "focused_pane": self.focused_pane_id}

    def restore_snapshot(
        self,
        data: Mapping[str, Any],
        *,
        available_sessions: set[str],
        valid_file: Callable[[str], bool],
    ) -> list[str]:
        """Rebuild the workspace from :meth:`snapshot`.

        Missing files are returned so the caller can report them; session tabs
        whose runtime is no longer present are dropped silently.  Malformed
        nodes are skipped and ratios are normalized.
        """
        dropped: list[str] = []
        used_tabs: set[tuple[str, str]] = set()
        used_nodes: set[str] = set()

        def next_pane_id(raw: Any, prefix: str = "pane") -> str:
            if isinstance(raw, str) and raw and raw not in used_nodes:
                used_nodes.add(raw)
                return raw
            generated = self._next_id(prefix)
            used_nodes.add(generated)
            return generated

        def decode(raw: Any) -> Node | None:
            if not isinstance(raw, Mapping):
                return None
            kind_raw = raw.get("type")
            if kind_raw == "pane":
                kind_raw = raw.get("kind")
                kind = (
                    kind_raw
                    if isinstance(kind_raw, str)
                    and kind_raw in ("session", "code", "mixed")
                    else "mixed"
                )
                pane = Pane(id=next_pane_id(raw.get("id")), kind=kind)
                tabs_raw = raw.get("tabs")
                if isinstance(tabs_raw, list):
                    for item in tabs_raw:
                        if not isinstance(item, Mapping):
                            continue
                        tkind = item.get("kind")
                        ref = item.get("ref")
                        if not isinstance(ref, str) or not ref:
                            continue
                        key = (str(tkind), ref)
                        if tkind == "file":
                            if not valid_file(ref):
                                if ref not in dropped:
                                    dropped.append(ref)
                                continue
                            if key in used_tabs:
                                continue
                            used_tabs.add(key)
                            pane.add(Tab.for_file(ref), activate=False)
                        elif tkind == "session":
                            if ref not in available_sessions or key in used_tabs:
                                continue
                            used_tabs.add(key)
                            pane.add(Tab.for_session(ref), activate=False)
                active = raw.get("active")
                if isinstance(active, str) and pane.tab(active) is not None:
                    pane.active_tab_id = active
                elif pane.tabs:
                    pane.active_tab_id = pane.tabs[0].id
                return pane
            if kind_raw == "split":
                children_raw = raw.get("children")
                if not isinstance(children_raw, list):
                    return None
                ratios_raw = raw.get("ratios")
                nodes: list[Node] = []
                ratios: list[float] = []
                for index, item in enumerate(children_raw):
                    child = decode(item)
                    if child is None:
                        continue
                    ratio = 1.0
                    if isinstance(ratios_raw, list) and index < len(ratios_raw):
                        value = ratios_raw[index]
                        if (
                            isinstance(value, (int, float))
                            and not isinstance(value, bool)
                            and value > 0
                        ):
                            ratio = float(value)
                    nodes.append(child)
                    ratios.append(ratio)
                if not nodes:
                    return None
                if len(nodes) == 1:
                    return nodes[0]
                total = sum(ratios) or float(len(nodes))
                raw_axis = raw.get("axis")
                axis: Axis = "vertical" if raw_axis == "vertical" else "horizontal"
                raw_id = raw.get("id")
                node_id = (
                    raw_id
                    if isinstance(raw_id, str)
                    and raw_id
                    and raw_id not in used_nodes
                    else self._next_id("split")
                )
                used_nodes.add(node_id)
                return SplitNode(
                    id=node_id,
                    axis=axis,
                    children=nodes,
                    ratios=[ratio / total for ratio in ratios],
                )
            return None

        def has_tabs(node: Node) -> bool:
            if isinstance(node, Pane):
                return bool(node.tabs)
            return any(has_tabs(child) for child in node.children)

        root = decode(data.get("root"))
        if root is None or not has_tabs(root):
            return dropped
        self.root = root
        for pane in list(self.panes()):
            if not pane.tabs and len(self.panes()) > 1:
                self.collapse_if_empty(pane.id)
        focused = data.get("focused_pane")
        if isinstance(focused, str) and self.pane(focused) is not None:
            self.focused_pane_id = focused
        else:
            panes = self.panes()
            self.focused_pane_id = panes[0].id if panes else _SESSION_PANE_ID
        return dropped

    # -- drag and drop -----------------------------------------------------

    def move_tab(
        self,
        tab_id: str,
        target_pane_id: str,
        index: int | None = None,
        *,
        activate: bool = True,
    ) -> Tab | None:
        """Move a tab to another pane or reorder it within the same pane.

        ``index`` is the insertion slot in the destination list after the tab
        has been removed from its source, so dropping onto a tab's original
        index moves a tab from the left to after it and from the right to
        before it.
        """
        located = self._locate_tab(tab_id)
        target = self.pane(target_pane_id)
        if located is None or target is None:
            return None
        source, tab, source_index = located
        if source.id == target.id:
            was_active = source.active_tab_id == tab_id
            source.tabs.pop(source_index)
            pos = len(source.tabs) if index is None else max(0, min(len(source.tabs), index))
            source.tabs.insert(pos, tab)
            if was_active or activate or source.active_tab_id is None:
                source.active_tab_id = tab_id
            self.focused_pane_id = source.id
            return tab
        source.remove(tab_id)
        target.add(tab, index, activate=activate)
        if not source.tabs:
            self.collapse_if_empty(source.id)
        self.focused_pane_id = target.id
        return tab

    def _place_existing_tab(
        self,
        tab_id: str,
        target_pane_id: str,
        edge: str = "center",
        index: int | None = None,
    ) -> bool:
        if edge not in _EDGES:
            edge = "center"
        located = self._locate_tab(tab_id)
        target = self.pane(target_pane_id)
        if located is None or target is None:
            return False
        source, tab, _ = located
        if edge == "center":
            if index is None:
                if source.id == target.id:
                    if not target.activate(tab_id):
                        return False
                    self.focused_pane_id = target.id
                    return True
                return (
                    self.move_tab(tab_id, target_pane_id, None, activate=True)
                    is not None
                )
            same_pane = source.id == target.id
            return (
                self.move_tab(
                    tab_id,
                    target_pane_id,
                    index,
                    activate=not same_pane,
                )
                is not None
            )
        if source.id == target.id and len(source.tabs) <= 1:
            return False
        source.remove(tab_id)
        if not source.tabs:
            self.collapse_if_empty(source.id)
        target = self.pane(target_pane_id)
        if target is None:
            return False
        kind = "code" if tab.kind == "file" else "session"
        new_pane = Pane(id=self._next_id("pane"), kind=kind)
        new_pane.add(tab)
        if not self.split_with_pane(target_pane_id, new_pane, edge):
            target.add(tab, index)
            return False
        self.focused_pane_id = new_pane.id
        return True

    def _insert_new_tab(
        self,
        tab: Tab,
        target: Pane,
        edge: str,
        index: int | None,
    ) -> bool:
        if edge not in _EDGES or edge == "center":
            target.add(tab, index, activate=True)
            self.focused_pane_id = target.id
            return True
        kind = "code" if tab.kind == "file" else "session"
        new_pane = Pane(id=self._next_id("pane"), kind=kind)
        new_pane.add(tab)
        if not self.split_with_pane(target.id, new_pane, edge):
            return False
        self.focused_pane_id = new_pane.id
        return True

    def drop_tab(
        self,
        tab_id: str,
        target_pane_id: str,
        edge: str = "center",
        index: int | None = None,
    ) -> bool:
        """Drop a tab on a pane center (optionally at an index) or edge."""
        return self._place_existing_tab(tab_id, target_pane_id, edge, index)

    def open_file_at(
        self,
        path: str,
        target_pane_id: str,
        edge: str = "center",
        index: int | None = None,
        title: str = "",
    ) -> bool:
        """Open or move a file tab into a specific pane center or edge."""
        found = self.find("file", path)
        if found is not None:
            return self._place_existing_tab(found[1].id, target_pane_id, edge, index)
        target = self.pane(target_pane_id)
        if target is None:
            return False
        return self._insert_new_tab(Tab.for_file(path, title), target, edge, index)

    def open_session_at(
        self,
        runtime: str,
        target_pane_id: str,
        edge: str = "center",
        title: str = "",
    ) -> bool:
        """Open or move a session tab into a specific pane center or edge."""
        found = self.find("session", runtime)
        if found is not None:
            return self._place_existing_tab(found[1].id, target_pane_id, edge)
        target = self.pane(target_pane_id)
        if target is None:
            return False
        return self._insert_new_tab(Tab.for_session(runtime, title), target, edge, None)

    def move_pane(
        self,
        source_pane_id: str,
        target_pane_id: str,
        edge: str = "center",
    ) -> bool:
        """Move a whole pane to an edge of another pane or merge into it."""
        if source_pane_id == target_pane_id:
            return False
        source = self.pane(source_pane_id)
        if source is None or self.pane(target_pane_id) is None:
            return False
        if isinstance(self.root, Pane):
            return False
        if not self._remove_pane(source_pane_id):
            return False
        target = self.pane(target_pane_id)
        if target is None:
            return False
        if edge not in _EDGES or edge == "center":
            had_active = source.active_tab_id
            for tab in source.tabs:
                target.add(tab, activate=False)
            if had_active is not None:
                target.active_tab_id = had_active
            source.tabs.clear()
            self.focused_pane_id = target.id
            return True
        if not self.split_with_pane(target_pane_id, source, edge):
            return False
        self.focused_pane_id = source.id
        return True

    def merge_pane(self, source_pane_id: str, target_pane_id: str) -> bool:
        return self.move_pane(source_pane_id, target_pane_id, "center")

    def move_tab_to_edge(self, tab_id: str, target_pane_id: str, edge: str) -> bool:
        return self.drop_tab(tab_id, target_pane_id, edge)

    def move_pane_to_edge(self, source_pane_id: str, target_pane_id: str, edge: str) -> bool:
        return self.move_pane(source_pane_id, target_pane_id, edge)

    def as_edge(self, value: str) -> DropEdge:
        if value in _EDGES:
            return cast(DropEdge, value)
        return "center"


__all__ = [
    "Axis",
    "DropEdge",
    "Node",
    "Pane",
    "SplitNode",
    "Tab",
    "TabKind",
    "Workspace",
]
