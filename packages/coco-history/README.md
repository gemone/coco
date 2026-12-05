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

One file, the state home's `history.yaml`, keyed by session id -- the same
file, in the same shape, the front's own state module kept before this plugin
existed, so existing rings carry over untouched. The state-home levers are
the core's: `COCO_STATE_HOME` relocates the file, an explicit
`COCO_CONFIG_HOME` keeps it beside the configuration, and the section's own
`path` wins over both. Each ring keeps its last
hundred lines (a line longer than 2000 characters is dropped -- pasted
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
