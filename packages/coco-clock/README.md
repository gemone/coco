# coco-clock

The clock plugin: contributes the current local time to every turn's system
prompt through `SystemSpec.system_context`.

The loop rebuilds the system prompt each turn, so the fragment is read then,
never cached at startup. The time is local and timezone-aware, rendered as ISO
8601 with an explicit weekday:

```
Current local time: 2026-11-11T14:23:05+08:00 (Wednesday).
```

The fragment is not a session message and is never persisted. No configuration.

Install it by listing `clock` in a profile, ahead of `context`; the three
shipped profiles do.
