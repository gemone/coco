"""Assembly contracts: host-supplied plugin sources and explicit project roots."""

from __future__ import annotations

from typing import Any

import pytest
from coco.api.assembly import AssemblyRequest, PluginSource, ProjectRef
from coco.api.errors import ContractViolation
from coco.api.plugin import Plugin
from coco.core.config import load
from coco.core.plan import plan
from coco.core.yaml import write_yaml


class Marker(Plugin):
    pass


def test_plugin_source_builds_through_its_factory():
    made = Marker()
    source = PluginSource(key="marker", cls=Marker, factory=lambda: made)
    assert source.build() is made

    bad: Any = lambda: object()
    with pytest.raises(ContractViolation):
        PluginSource(key="marker", cls=Marker, factory=bad).build()


def test_plan_uses_external_sources_and_project_root(tmp_path, coco_home):
    root = tmp_path / "project"
    root.mkdir()
    source = PluginSource(key="marker", cls=Marker, factory=Marker)
    request = AssemblyRequest(
        profile="default",
        project=ProjectRef(key="project", root=root, name="project"),
        sources={},
        extra={"marker": source},
        runtime_id="runtime-1",
    )
    planned = plan(request)
    assert planned.root == root
    assert planned.project is not None
    assert planned.project.key == "project"
    assert planned.runtime_id == "runtime-1"
    assert [entry.key for entry in planned.order] == ["marker"]


def test_config_load_honours_an_explicit_root(tmp_path, coco_home):
    root = tmp_path / "project"
    (root / ".coco").mkdir(parents=True)
    write_yaml(root / ".coco" / "config.yaml", {"core": {"profile": "rooted"}})
    assert load(root).core.profile == "rooted"
