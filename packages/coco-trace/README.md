# coco-trace

The execution-trace recorder: subscribes to every bus event and appends one
JSON line per event to a file. It is the audit side of the session, kept apart
from the ledger.

The session store writes the committed conversation: what the human said and
what the agent finally replied, turn by turn. Retries, rollbacks, corrective
prompts and tool reviews are execution, not conversation, so they never enter
that ledger. They do reach the bus, and this plugin records them.

## Configuration

```yaml
trace:
  path: /var/log/coco/events.jsonl
  enabled: true   # default; false turns the recorder inert
```

Without a `trace` section, without a `path`, or with `enabled: false`,
the plugin is inert: it subscribes to nothing and writes nothing. The section
is declared as a struct (`TraceConfig`, what `coco explain trace` prints):
`path` is text, `enabled` a boolean -- a string that reads as one converts
(`"true"` is accepted), other text (`off`) is a configuration error naming
the field. The knob
defaults to true; it exists so a config layer can turn
recording off without deleting the path. The parent directories are created on
setup. A path is fixed for the life of the process: the recorder has no session
identity at setup time, so a `{session}` placeholder is **not** substituted --
point it at a per-process file instead.

## Records

One JSON object per line, flushed after each event:

```json
{"ts": "2026-11-15T09:30:05.123456+00:00", "seq": 7, "trace_id": "t7", "kind": "tool.started", "detail": {"tool": "read_file", "args": "{\"path\": \"a.py\"}"}}
```

- `ts` -- when the recorder handled the event, ISO 8601 with the UTC offset.
- `seq` -- the bus sequence number, assigned at emit time.
- `trace_id` -- the causal chain the event belongs to.
- `kind` -- the event kind, e.g. `turn.started`, `tool.finished`, `review`.
- `detail` -- the kind-specific payload exactly as the producer emitted it, or
  `null` when there is none.

The subscription is a wildcard: every kind is recorded, including the ones the
core adds later. Delivery is per trace, so records of one chain land in order;
across chains the file order is arrival order, which is what `seq` disambiguates.

## Consuming

The recorder is a pure producer: it keeps every bus event at full fidelity --
`assistant.reasoning` fragments and `review` text included, verbatim. There is
no sampling and no schema trimming, by design: a consumer that needs a summary
can derive it from the full record, but a consumer that needs the original text
cannot recover it from a summary.

Consumers read the JSONL file or subscribe to the bus themselves and filter on
their side. One JSON object per line, so `jq`, a line iterator or a recursive
`grep` over `kind` all work without a parser for the whole file:

    jq -r 'select(.kind == "review") | .detail.text' events.jsonl

Fields: `ts`, `seq`, `trace_id`, `kind`, `detail` (kind-specific, `null` when
absent). Evals and plugins that only care about, say, `tool.finished` or
`quota`-shaped errors apply that filter when reading; the trace stays complete.

Install it by listing `trace` in a profile. It provides no capability and needs
no ordering: nothing else depends on it.
