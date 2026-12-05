# coco-sessions

The coco session store: every conversation lands on disk as one JSONL turn log
(`{id}.jsonl`), one line per turn, folded back into a `Session` on load and kept
pruned to a rolling window. Model reasoning is stored separately in a
`{id}.reasoning.jsonl` sidecar (full text, one line per call); the turn line
keeps only `reasoning_chars`, so the ledger carries the conversation body.
`SessionStore.reasoning()` reads the sidecar back. Depends only on `coco-api` -- the `Sessions`
capability -- plus `platformdirs`, and registers through the same `coco.plugins`
entry point any third-party store would use.

Session ids are opaque uuid4 hex: uniqueness is probabilistic in the 128-bit
space, with the begin line's exclusive create as the deterministic backstop,
and listings order by the `updated` stamp.

## Events

The store emits its own lifecycle events on the bus: `sessions.begun` on every
`begin` (a fresh id or a resumed one) and `sessions.loaded` when a stored
conversation comes back (`load` and `latest`), each carrying `{"id": ...}`.
The kinds are namespaced by the store's entry-point key, so journalers record
the store's callers and the history plugin tracks the active session from the
bus. Emission is best-effort: a bus that refuses never blocks the persistence
path.

