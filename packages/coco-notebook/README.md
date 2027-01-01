# coco-notebook

Structured read/edit support for Jupyter notebooks (`.ipynb`). A notebook is a
JSON document whose cell sources are arrays of escaped strings interleaved with
outputs, execution counts, ids and metadata; the generic text tools see only
that JSON. This plugin contributes two tools over the parsed notebook:

- `notebook_read(path, cell=None)` — with no `cell`, renders each cell as
  `# [n] <type>` followed by its source and a one-line output summary; with
  `cell`, returns that cell's source only.
- `notebook_edit(path, cell, action, source=None, after=None)` — actions
  `replace_source`, `insert` and `delete` against the parsed cell list. The
  notebook is re-serialized with every other field preserved (outputs,
  execution counts, ids, metadata) and written atomically. A file that does not
  parse as a notebook is refused with a clear error and left untouched.

Paths resolve against the session's working root like the other file tools; a
path outside the tree is refused. Both tools are read-only for `notebook_read`
and editing for `notebook_edit`; no notebook execution.

Guidance: for `.ipynb` files use these tools instead of `read_file`/`edit_file`.

Install it by listing `notebook` in a profile.
