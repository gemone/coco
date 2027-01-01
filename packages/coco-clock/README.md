# coco-clock

The clock plugin: delivers the current local time to the model as a call-time
note through `TurnNotesSpec.turn_notes`.

The loop consults `turn_notes` before every model call of a turn -- the first
call included -- and stages the returned text as a user-role message that call
alone sees; it never reaches the ledger or the session store. The system
prompt (`ModelSpec.system`) stays byte-identical across turns and tool rounds,
so a prompt cache keeps its prefix.

A reading is delivered only when it differs from the last one delivered to the
session: the first call of a turn carries the time, and repeated calls in the
same second return `None`. The time is read in the hook, never cached in
`setup`, so every delivered reading reflects the call it is attached to. It is
local and timezone-aware, rendered as ISO 8601 with an explicit weekday:

```
Current local time: 2026-11-11T14:23:05+08:00 (Wednesday).
```

No configuration. Install it by listing `clock` in a profile.
