# coco-sessions

The coco session store: every conversation lands on disk as one JSONL turn log
(`{id}.jsonl`), one line per turn, folded back into a `Session` on load and kept
pruned to a rolling window. Depends only on `coco-api` -- the `Sessions`
capability -- plus `platformdirs`, and registers through the same `coco.plugins`
entry point any third-party store would use.

Session ids are opaque uuid4 hex: uniqueness is probabilistic in the 128-bit
space, with the begin line's exclusive create as the deterministic backstop,
and listings order by the `updated` stamp.
