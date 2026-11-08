# coco-sessions

The coco session store: every conversation lands on disk as one JSONL turn log
(`{id}.jsonl`), one line per turn, folded back into a `Session` on load and kept
pruned to a rolling window. Depends only on `coco-api` -- the `Sessions`
capability -- plus `platformdirs`, and registers through the same `coco.plugins`
entry point any third-party store would use.
