"""The notebook plugin: structured cell-level read/edit of Jupyter notebooks.

One regression test over a fixture notebook pins the contract: ``notebook_read``
returns the cells' sources, ``notebook_edit`` replaces one cell's source, and
the result re-parses as valid JSON with the same cell count and untouched
metadata/outputs, the edited source present verbatim. A second small test pins
the plugin's tools and guidance through the real hook machinery.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from coco.api.models import Session
from coco.api.provider import ModelSpec
from coco.notebook import Notebook, NotebookEdit, NotebookRead

from conftest import assembly, plan_of

pytestmark = pytest.mark.anyio

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "sample.ipynb"

NEW_SOURCE = 'answer = 42\nprint("the answer is", answer)\n'


async def test_notebook_read_and_edit_preserve_the_rest_of_the_notebook(tmp_path):
    before = json.loads(FIXTURE.read_text(encoding="utf-8"))
    notebook = tmp_path / "demo.ipynb"
    shutil.copyfile(FIXTURE, notebook)
    read = NotebookRead(root=tmp_path)
    edit = NotebookEdit(root=tmp_path)

    rendered = await read.run({"path": "demo.ipynb"})

    assert "# [0] markdown" in rendered
    assert "# [1] code" in rendered
    assert "A small fixture for the notebook tools." in rendered
    assert "x = 2\nx + x" in rendered
    assert 'print("done")' in rendered

    result = await edit.run(
        {"path": "demo.ipynb", "cell": 1, "action": "replace_source", "source": NEW_SOURCE}
    )
    assert "replaced the source of cell 1" in result

    after = json.loads(notebook.read_text(encoding="utf-8"))
    assert len(after["cells"]) == len(before["cells"])
    assert after["metadata"] == before["metadata"]
    assert after["nbformat"] == before["nbformat"]
    assert after["nbformat_minor"] == before["nbformat_minor"]
    edited = after["cells"][1]
    original = before["cells"][1]
    source = edited["source"]
    assert (source if isinstance(source, str) else "".join(source)) == NEW_SOURCE
    assert edited["outputs"] == original["outputs"]
    assert edited["execution_count"] == original["execution_count"]
    assert edited["id"] == original["id"]
    assert edited["metadata"] == original["metadata"]
    assert after["cells"][0] == before["cells"][0]
    assert after["cells"][2] == before["cells"][2]


async def test_notebook_edit_refuses_a_file_that_is_not_a_notebook(tmp_path):
    bogus = tmp_path / "not.ipynb"
    bogus.write_text("{not json", encoding="utf-8")

    with pytest.raises(ValueError, match="does not parse as a notebook"):
        await NotebookEdit(root=tmp_path).run(
            {"path": "not.ipynb", "cell": 0, "action": "delete"}
        )

    assert bogus.read_text(encoding="utf-8") == "{not json"


async def test_the_plugin_contributes_both_tools_and_guidance():
    session = Session(id="s")
    spec = ModelSpec(id="m")
    async with assembly(plan_of(Notebook)) as (ctx, asm):
        await asm.setup_all()
        tools = {
            tool.name
            for batch in ctx.hook.tools(session=session, spec=spec)
            for tool in batch
        }
        guidance = [
            line
            for batch in ctx.hook.tool_guidance(
                session=session,
                spec=spec,
                tools=frozenset({"notebook_read", "notebook_edit"}),
            )
            for line in batch
        ]

    assert tools == {"notebook_read", "notebook_edit"}
    assert len(guidance) == 1
    assert "read_file" in guidance[0] and "edit_file" in guidance[0]


async def test_notebook_tools_refuse_an_oversized_notebook(tmp_path):
    big = tmp_path / "big.ipynb"
    payload = {"cells": [{"cell_type": "code", "source": "x" * (1024 * 1024 + 1)}]}
    big.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=r"over the 1048576-byte limit"):
        await NotebookRead(root=tmp_path).run({"path": "big.ipynb"})

    with pytest.raises(ValueError, match=r"over the 1048576-byte limit"):
        await NotebookEdit(root=tmp_path).run(
            {"path": "big.ipynb", "cell": 0, "action": "delete"}
        )

    assert big.read_text(encoding="utf-8") == json.dumps(payload)
