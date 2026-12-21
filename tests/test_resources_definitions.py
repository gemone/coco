"""Plan-time loading and static validation of plugin resource definitions."""

from __future__ import annotations

import importlib.util
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest

from coco.api.config import AppConfig
from coco.api.errors import ContractViolation
from coco.core.discovery import PluginSource
from coco.core.resolve import solve
from coco.core.resources.definitions import (
    CORE_OWNER,
    builtin_definitions,
    core_version,
    load_plugin_resources,
)

VALID_DEFINITION = """
kind: Bookmark
scope: user
retention: durable
spec:
  url: {type: text, required: true}
  title: {type: text, default: ""}
  tags: {type: list, of: text, default: []}
status:
  checked_at: {type: timestamp, nullable: true}
views:
  list:
    surface: overlay
    component: list
    title: bookmarks
    columns:
      - {label: title, bind: "{spec.title}"}
      - {label: url, bind: "{spec.url}"}
    search: true
    row_action: open
    kind_actions: [add]
    empty: no bookmarks
  add:
    surface: overlay
    component: form
    title: add bookmark
    fields:
      - {name: url, label: url, required: true}
      - {name: title, label: title, placeholder: optional}
      - {name: tags, label: tags, options: "{spec.tags}"}
    submit_action: add
  detail:
    surface: inspector
    component: detail
    title: bookmark
    sections:
      - fields:
          - {label: url, bind: "{spec.url}"}
          - {label: checked, bind: "{status.checked_at}", format: timestamp}
  status:
    surface: status
    component: status
    label: "{spec.title}"
    value: "{spec.tags}"
    tone: "{status.checked_at}"
    slot: segment
    order: 2
actions:
  add:
    label: add
    kind_level: true
    key: a
    input:
      url: {type: text, required: true}
      title: {type: text, default: ""}
  open: {label: open}
  remove: {label: remove, tone: error}
immutable: [url]
concurrency: 2
"""


def make_source(
    tmp_path: Path,
    *,
    key: str = "bookmarks",
    version: str = "0.4.0",
    files: dict[str, str] | None = None,
    migrations: dict[str, str] | None = None,
    resource_files: tuple[str, ...] = ("resources/*.yaml",),
    migration_dir: str | None = "migrations",
) -> PluginSource:
    root = tmp_path / f"pkg_{uuid.uuid4().hex[:8]}"
    (root / "resources").mkdir(parents=True)
    chosen = {"bookmark.yaml": VALID_DEFINITION} if files is None else files
    for name, content in chosen.items():
        path = root / "resources" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    for rel, content in (migrations or {}).items():
        path = root / "migrations" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    module_name = f"res_test_plugin_{uuid.uuid4().hex[:8]}"
    module_file = root / f"{module_name}.py"
    module_file.write_text(
        "from coco.api.plugin import Plugin\n"
        "class TestPlugin(Plugin):\n"
        f"    resource_files = {resource_files!r}\n"
        f"    migration_dir = {migration_dir!r}\n",
        encoding="utf-8",
    )
    spec = importlib.util.spec_from_file_location(module_name, module_file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return PluginSource(
        key=key,
        cls=module.TestPlugin,
        dist=f"coco-{key}",
        version=version,
    )


def load(source: PluginSource) -> Any:
    return load_plugin_resources(source)


def test_valid_definition_loads_with_version_and_schema_hash(tmp_path):
    source = make_source(tmp_path, version="0.4.0")
    loaded = load(source)
    assert loaded.owner == "bookmarks"
    assert loaded.version == "0.4.0"
    (definition,) = loaded.definitions
    assert definition.type == "bookmarks/Bookmark"
    assert definition.owner == "bookmarks" and definition.kind == "Bookmark"
    assert definition.scope == "user" and definition.retention == "durable"
    assert definition.version == "0.4.0"
    assert len(definition.schema_hash) == 64
    assert definition.immutable == frozenset({"url"})
    assert definition.concurrency == 2
    assert [field.name for field in definition.schema.spec] == ["url", "title", "tags"]
    assert definition.schema.spec[0].required is True
    assert definition.schema.spec[1].default == ""
    assert definition.schema.status[0].nullable is True
    assert [view.name for view in definition.views] == ["list", "add", "detail", "status"]
    assert definition.view("list").surface == "overlay"
    assert definition.view("list").config["row_action"] == "open"
    assert definition.view("list").config["kind_actions"] == ("add",)
    assert definition.action("add").kind_level is True
    assert definition.action("remove").tone == "error"
    assert loaded.migrations == ()


def test_scope_and_retention_pairs_are_enforced(tmp_path):
    for scope, retention in (
        ("session", "durable"),
        ("assembly", "session"),
        ("assembly", "durable"),
        ("user", "ephemeral"),
        ("user", "session"),
    ):
        yaml = VALID_DEFINITION.replace("scope: user", f"scope: {scope}").replace(
            "retention: durable", f"retention: {retention}"
        )
        source = make_source(tmp_path, files={"bad.yaml": yaml})
        with pytest.raises(ContractViolation, match="is not allowed for scope"):
            load(source)


@pytest.mark.parametrize(
    ("yaml", "message"),
    [
        ("kind: [unclosed", "not valid YAML"),
        ("kind: Note\nscope: user\nretention: durable\nbogus: 1\n", "unknown key"),
        ("kind: Note\nscope: nowher\nretention: durable\n", "scope must be one of"),
        (
            "kind: Note\nscope: user\nretention: durable\nspec:\n  x: {type: text, nope: 1}\n",
            "unknown key",
        ),
        (
            "kind: Note\nscope: user\nretention: durable\nspec:\n  x: {type: ghost}\n",
            "unknown field type",
        ),
        (
            "kind: Note\nscope: user\nretention: durable\nspec:\n  x: {type: text}\nviews:\n  l:\n    surface: overlay\n    component: list\n    columns:\n      - {label: x, bind: '{spec.missing}'}\n",
            "does not exist in the spec schema",
        ),
        (
            "kind: Note\nscope: user\nretention: durable\nspec:\n  x: {type: text}\nviews:\n  l:\n    surface: overlay\n    component: list\n    row_action: ghost\n",
            "unknown action",
        ),
        (
            "kind: Note\nscope: user\nretention: durable\nviews:\n  l:\n    surface: overlay\n    component: ghost\n",
            "component must be one of",
        ),
        (
            "kind: Note\nscope: user\nretention: durable\nviews:\n  l:\n    surface: ghost\n    component: list\n",
            "surface must be one of",
        ),
        (
            "kind: Note\nscope: user\nretention: durable\nspec:\n  x: {type: text}\nactions:\n  a:\n    label: a\n    input:\n      n: {type: int}\n    args: {n: oops}\n",
            "static argument",
        ),
        (
            "kind: Note\nscope: user\nretention: durable\nspec:\n  x: {type: text}\nimmutable: [missing]\n",
            "does not exist in the spec schema",
        ),
        (
            "kind: Note\nscope: user\nretention: durable\nconcurrency: 0\n",
            "concurrency must be an integer >= 1",
        ),
        (
            "kind: Note\nscope: user\nretention: durable\nspec:\n  x: {type: text}\nviews:\n  l:\n    surface: overlay\n    component: list\n    columns:\n      - {label: x, bind: '{spec.x}', format: ghost}\n",
            "format must be one of",
        ),
        (
            "kind: Note\nscope: user\nretention: durable\nviews:\n  l:\n    surface: overlay\n    component: status\n    tone: ghost\n",
            "tone must be one of",
        ),
        (
            "kind: Note\nscope: user\nretention: durable\nspec:\n  x: {type: text}\nviews:\n  l:\n    surface: overlay\n    component: detail\n    when: '{spec.missing}'\n",
            "does not exist in the spec schema",
        ),
    ],
)
def test_bad_definitions_are_rejected(tmp_path, yaml, message):
    source = make_source(tmp_path, files={"bad.yaml": yaml})
    with pytest.raises(ContractViolation, match=message):
        load(source)


def test_duplicate_kind_in_one_plugin_is_rejected(tmp_path):
    source = make_source(
        tmp_path, files={"a.yaml": VALID_DEFINITION, "b.yaml": VALID_DEFINITION}
    )
    with pytest.raises(ContractViolation, match="duplicate resource type"):
        load(source)


def test_missing_literal_resource_file_is_rejected(tmp_path):
    source = make_source(tmp_path, resource_files=("resources/missing.yaml",))
    with pytest.raises(ContractViolation, match="not found"):
        load(source)


def test_wildcard_with_no_matches_is_allowed(tmp_path):
    source = make_source(tmp_path, files={}, resource_files=("resources/*.yaml",))
    loaded = load(source)
    assert loaded.definitions == ()


def test_builtin_definitions_cover_notice_and_status_item():
    definitions = {item.type: item for item in builtin_definitions()}
    assert set(definitions) == {"core/Notice", "core/StatusItem"}
    notice = definitions["core/Notice"]
    assert notice.owner == CORE_OWNER
    assert notice.scope == "assembly" and notice.retention == "ephemeral"
    assert notice.action("dismiss") is not None
    inline = notice.view("inline")
    toast = notice.view("toast")
    assert inline is not None and inline.surface == "inline"
    assert toast is not None and toast.surface == "toast"
    assert notice.version == core_version()
    status = definitions["core/StatusItem"]
    assert status.action("none") is None
    status_view = status.view("status")
    assert status_view is not None and status_view.surface == "status"
    assert status_view.component == "status"


def test_plan_loads_plugin_resources_and_rejects_builtin_collision(tmp_path):
    good = make_source(tmp_path, key="bookmarks")
    plan = solve(["bookmarks"], {"bookmarks": good}, AppConfig(), "default")
    assert [d.type for item in plan.resources for d in item.definitions] == [
        "bookmarks/Bookmark"
    ]
    collision = make_source(
        tmp_path,
        key="core",
        files={
            "notice.yaml": (
                "kind: Notice\nscope: assembly\nretention: ephemeral\n"
                "spec:\n  text: {type: text}\n"
            )
        },
    )
    with pytest.raises(ContractViolation, match="duplicate resource type"):
        solve(["core"], {"core": collision}, AppConfig(), "default")


def test_migration_directories_load_in_pep440_and_filename_order(tmp_path):
    migration = (
        "kind: Bookmark\noperations:\n"
        "  - {op: move, from: spec.url, to: spec.href}\n"
    )
    source = make_source(
        tmp_path,
        version="0.10.0",
        migrations={
            "0.9.0/0002-b.yaml": migration,
            "0.9.0/0001-a.sql": "UPDATE resources SET spec = spec;",
            "0.10.0/0001-c.yaml": migration,
            "0.4.0/0001-d.yaml": migration,
        },
    )
    loaded = load(source)
    assert [item.target_version for item in loaded.migrations] == ["0.4.0", "0.9.0", "0.10.0"]
    assert [item.name for item in loaded.migrations[1].files] == ["0001-a.sql", "0002-b.yaml"]
    first = loaded.migrations[0].files[0]
    assert first.kind == "yaml" and first.kinds == ("Bookmark",)
    assert first.operations[0][0] == "move"
    assert len(first.checksum) == 64
    assert loaded.migrations[1].files[1].kind == "yaml"


@pytest.mark.parametrize(
    ("rel", "content", "message"),
    [
        ("not-a-version/0001-a.yaml", "kind: Bookmark\noperations: []\n", "not a valid PEP 440"),
        ("0.5.0/0001-a.txt", "x", "unsupported extension"),
        ("0.5.0/0001-a.yaml", "kind: Bookmark\noperations: []\nextra: 1\n", "unknown key"),
        ("0.5.0/0001-a.yaml", "kind: Ghost\noperations: []\n", "undeclared kind"),
        ("0.5.0/0001-a.yaml", "kind: Bookmark\nkinds: [Bookmark]\noperations: []\n", "exactly one of kind or kinds"),
        ("0.5.0/0001-a.yaml", "kind: Bookmark\noperations:\n  - {op: ghost, path: spec.url}\n", "unknown migration operation"),
        ("0.5.0/0001-a.yaml", "kind: Bookmark\noperations:\n  - {op: remove, path: 'spec.items[0]'}\n", "array indexing"),
        ("0.5.0/0001-a.yaml", "kind: Bookmark\noperations:\n  - {op: remove, path: spec.url, extra: 1}\n", "unknown key"),
        ("0.5.0/0001-a.yaml", "kind: Bookmark\noperations:\n  - {op: convert, path: spec.url, to: ghost}\n", "convert: to must be"),
    ],
)
def test_bad_migration_directories_are_rejected(tmp_path, rel, content, message):
    source = make_source(tmp_path, version="1.0.0", migrations={rel: content})
    with pytest.raises(ContractViolation, match=message):
        load(source)


def test_migration_non_directory_entry_is_rejected(tmp_path):
    source = make_source(tmp_path, version="1.0.0", migrations={"0.5.0/0001-a.yaml": "kind: Bookmark\noperations: []\n"})
    # Drop a stray file directly in migrations/.
    module = sys.modules[source.cls.__module__]
    assert module.__file__ is not None
    migrations_root = Path(module.__file__).resolve().parent / "migrations"
    (migrations_root / "stray.yaml").write_text("kind: Bookmark\noperations: []\n", encoding="utf-8")
    with pytest.raises(ContractViolation, match="non-directory entry"):
        load(source)


def test_resource_path_escape_is_rejected(tmp_path):
    source = make_source(tmp_path, resource_files=("/tmp/*.yaml",))
    with pytest.raises(ContractViolation, match="must be relative"):
        load(source)


def test_plan_validation_runs_before_setup(tmp_path):
    bad = make_source(
        tmp_path,
        key="broken",
        files={"bad.yaml": "kind: Note\nscope: user\nretention: durable\nunknown: 1\n"},
    )
    with pytest.raises(ContractViolation, match="unknown key"):
        solve(["broken"], {"broken": bad}, AppConfig(), "default")

def test_migration_version_directories_may_exceed_the_plugin_version(tmp_path):
    source = make_source(
        tmp_path,
        version="0.2.0",
        migrations={"9.0.0/0001-a.yaml": "kind: Bookmark\noperations: []\n"},
    )
    loaded = load(source)
    assert [item.target_version for item in loaded.migrations] == ["9.0.0"]


def test_down_migration_files_pair_with_their_up_file(tmp_path):
    source = make_source(
        tmp_path,
        version="0.2.0",
        migrations={
            "0.3.0/0001-a.sql": "UPDATE resources SET spec = spec;",
            "0.3.0/0001-a.down.yaml": (
                "kind: Bookmark\noperations:\n"
                "  - {op: set, path: spec.url, value: down}\n"
            ),
            "0.3.0/0002-b.yaml": "kind: Bookmark\noperations: []\n",
        },
    )
    loaded = load(source)
    assert len(loaded.migrations) == 1
    directory = loaded.migrations[0]
    assert [item.name for item in directory.files] == ["0001-a.sql", "0002-b.yaml"]
    first, second = directory.files
    assert first.direction == "up" and first.kind == "sql"
    down = first.down
    assert down is not None
    assert down.direction == "down" and down.kind == "yaml"
    assert down.name == "0001-a.down.yaml"
    assert down.kinds == ("Bookmark",)
    assert down.operations[0][0] == "set"
    assert second.direction == "up" and second.down is None
    assert directory.down_files == (down,)


@pytest.mark.parametrize(
    ("migrations", "message"),
    [
        (
            {"0.3.0/0001-a.down.yaml": "kind: Bookmark\noperations: []\n"},
            "orphan down migration",
        ),
        (
            {"0.3.0/0001-a.down.txt": "x"},
            "unsupported extension",
        ),
        (
            {
                "0.3.0/0001-a.yaml": "kind: Bookmark\noperations: []\n",
                "0.3.0/0001-a.sql": "UPDATE resources SET spec = spec;",
            },
            "duplicate migration stem",
        ),
        (
            {
                "0.3.0/0001-a.yaml": "kind: Bookmark\noperations: []\n",
                "0.3.0/0001-a.down.yaml": "kind: Bookmark\noperations: []\n",
                "0.3.0/0001-a.down.sql": "UPDATE resources SET spec = spec;",
            },
            "duplicate down migration",
        ),
        (
            {
                "0.3.0/0001-a.yaml": "kind: Bookmark\noperations: []\n",
                "0.3.0/0001-a.down.yaml": "kind: Ghost\noperations: []\n",
            },
            "undeclared kind",
        ),
        (
            {
                "0.3.0/0001-a.yaml": "kind: Bookmark\noperations: []\n",
                "0.3.0/0001-a.down.yaml": (
                    "kind: Bookmark\noperations:\n"
                    "  - {op: ghost, path: spec.url}\n"
                ),
            },
            "unknown migration operation",
        ),
    ],
)
def test_bad_down_migration_files_are_rejected(tmp_path, migrations, message):
    source = make_source(tmp_path, version="0.2.0", migrations=migrations)
    with pytest.raises(ContractViolation, match=message):
        load(source)

