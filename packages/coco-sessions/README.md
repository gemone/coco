# coco-sessions

The coco session store: every conversation lands on disk as one JSONL turn log
(`{id}.jsonl`), one line per turn, folded back into a `Session` on load and kept
pruned to a rolling window. Model reasoning is stored separately in a
`{id}.reasoning.jsonl` sidecar (full text, one line per call); the turn line
keeps only `reasoning_chars`, so the ledger carries the conversation body.
`SessionStore.reasoning()` reads the sidecar back. Every landing line also
carries the session's `usage_anchor_from` boundary, restored on load. Depends
only on `coco-api` -- the `Sessions` capability -- and registers through the
same `coco.plugins` entry point any third-party store would use.

## Configuration

The `sessions` section is declared as `SessionsConfig` -- the definition
`coco explain sessions` prints; a value that does not match the declared type
fails with the field named:

| field | default | constraint | notes |
|:---|:---|:---|:---|
| `location` | `"user"` | `"user"` \| `"project"` | the user scope rides the core's grant (`<data home>/sessions/sessions/`); `project` drops the store into `.coco/sessions`, beside the project config |
| `keep` | 20 | at least 0 | rolling retention of the newest sessions; `0` keeps everything; the current session is never pruned |

## Storage

The store writes only where the core granted it a slot (`StoreSlot("sessions",
"data")` on the plugin): the user scope rides `<data home>/sessions/sessions/`
-- the plugin's key, then the slot -- which `COCO_DATA_HOME` relocates, and
`location: project` relocates it to `.coco/sessions`, beside the project
config. Before the grant the store wrote one level up, straight into
`<data home>/sessions/`; on setup those transcripts, their reasoning sidecars
and the `assets/` tree move into the granted directory, never over a file
already there.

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

