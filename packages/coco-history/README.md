# coco-history

The coco history plugin: each session's input ring, keyed on the session
lifecycle.

History is its own distribution: the agent consumes the `PromptHistory`
capability (`coco.api.history`), and the plugin itself learns the active
session from the events the sessions store emits, so the drive never has to
tell anyone which session is active. With no session events at all (no
sessions plugin in the profile, or `--ephemeral`), the ring stays
process-local and never persists.

## Storage

One file, `history.yaml` under the plugin's granted storage slot
(`StoreSlot("history")`: `<state home>/history/history/`), keyed by session
id, in the same shape the front's own state module kept before this plugin
existed. The file that predates the grant -- the state home's own
`history.yaml` -- moves into the granted directory on the first setup after
the move. The state-home levers are the core's: `COCO_STATE_HOME` relocates
the grant, an explicit `COCO_CONFIG_HOME` keeps the state home beside the
configuration, and the section's own `path` wins over both. The section is
declared as a struct (`HistoryConfig`, what `coco explain history` prints):
`path` is text, and a value of another kind is a configuration error naming
the field. Each ring keeps its last hundred lines (a line longer than 2000
characters is dropped -- pasted
documents stay in the session, not the file); the file keeps the rings of the
last sixteen sessions written, oldest first. Persistence is best-effort: an
unwritable file costs the persistence, never the submission.

## Events

The plugin subscribes to the sessions store's lifecycle kinds
(`sessions.begun`, `sessions.loaded` -- namespaced by that store's
entry-point key, documented there) to track the active session, and emits its
own record under `history.appended` (`{"session": id, "lines": "<n>"}` --
the event detail is a string mapping) so the
journalers see every write. The vocabulary is the producer's: nothing in
`coco-api` enumerates plugin events.
