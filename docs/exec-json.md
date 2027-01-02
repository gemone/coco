# `coco exec --json`

One prompt, one turn, exit. `coco exec` is the headless run mode: stdout is a
newline-delimited JSON (NDJSON) event stream and nothing else, diagnostics go
to stderr, and the process exit code carries the outcome.

```
coco exec --json [OPTIONS] [PROMPT]
```

- `--json` is required; without it the command exits 2 with a usage error.
- `PROMPT` is the positional one-shot prompt. When omitted, the whole of
  stdin is read as the one prompt (not line by line).
- `--profile/-p`, `--model`, `--new`, `--resume <prefix>`, `--ephemeral`,
  `--max-events N`, `--final-only` behave as on `coco chat`: `--ephemeral`
  cannot be combined with `--resume`.
- No slash commands are dispatched; the prompt is the turn's only input.

## Output contract

Every stdout line is one JSON object, flushed as it is written. Diagnostics —
startup reports, model notices, tool lines, review and notice text — go to
stderr only.

### Event envelope

Each conversation event is one envelope, extending `event_line`:

```json
{"v": 1, "seq": 12, "ts": "2027-01-01T00:00:00.000Z", "type": "assistant.delta", "kind": "assistant.delta", "data": {"text": "..."}}
```

| field | type | meaning |
|:---|:---|:---|
| `v` | integer | envelope schema version, `1` |
| `seq` | integer | the event's bus sequence number (monotonic per assembly) |
| `ts` | string | ISO-8601 UTC write time with milliseconds |
| `type` | string | lower-cased event kind with dots (e.g. `assistant.delta`) |
| `kind` | string | the event kind (`EventKind`, or a plugin's namespaced kind) |
| `data` | object or null | the event's `detail`, unchanged |

Events are emitted in delivery order. `--max-events N` caps the number of event
envelopes; the final `exec.result` line is not counted. `--final-only` emits
only the turn's `turn.finished` event envelope (and the final `exec.result`).

### `data` payloads by type

Data is exactly the event's `detail` (see `EventKind` in
`packages/coco-api/src/coco/api/models.py`):

| `type` | `data` |
|:---|:---|
| `turn.started` | `{"session": "<id>", "model": "<wire model id>"}` |
| `assistant.reasoning` | `{"text": "<fragment>"}` |
| `assistant.delta` | `{"text": "<fragment>"}` |
| `assistant.finished` | `{"reply": "..."}` plus, on a committed call, `"model"` and any reported token counts (`input_tokens`, `output_tokens`, `cache_read_input_tokens`, `cache_creation_input_tokens`) |
| `tool.started` | `{"call": "<id>", "tool": "<name>", "args": "<JSON text>"}` |
| `tool.finished` | `{"call": "<id>", "tool": "<name>", "result": "..."}` plus `"duration"` in seconds when the call was executed |
| `review` | `{"call": "<id>", "text": "..."}` |
| `retry` | `{"reason": "...", "attempt": "..."}` |
| `correction` | `{"text": "...", "reason": "..."}` |
| `rollback` | `{"reason": "..."}` |
| `guard` | `{"action": "nudge"\|"stop", "reason": "...", "rounds": N, "model_calls": N, "tool_calls": N, "elapsed_seconds": N, "no_progress_streak": N, "max_repeat": N, "input_tokens": N, "output_tokens": N}` |
| `error` | `{"category": "...", "text": "..."}` plus `"status"` when the provider reported an HTTP status |
| `history.registered` | `{"count": N, "chars": N}` |
| `notice` | `{"text": "...", "reason": "..."}` plus any fold fields |
| `turn.finished` | `{"reply": "..."}`, or `{"reply": "", "error": "<category>"}` when a provider error aborted the turn |

### Startup notices

A startup warning that would be plain text on line mode (a remembered model
that no longer resolves, an unreadable catalogue) is one object on stdout:

```json
{"v": 1, "type": "exec.notice", "data": {"text": "coco: ..."}}
```

### Result line

The last line is `exec.result`, written after the turn's `turn.finished`:

```json
{"v": 1, "type": "exec.result", "ok": true, "exit_code": 0, "session": "<id>", "reply": "..."}
```

On failure:

```json
{"v": 1, "type": "exec.result", "ok": false, "exit_code": 75, "session": "<id>", "error": {"category": "rate_limited", "text": "..."}}
```

`ok` is true only when the turn completed (`turn.finished` without `error`).
`session` is the session id; with `--ephemeral` it is the in-memory placeholder
`cli` and nothing is persisted.

## Exit codes

| code | meaning |
|:---|:---|
| 0 | the turn completed (`turn.finished` without `error`) |
| 1 | another provider failure (auth, billing, server, timeout, ...); `turn.finished` carries the error category |
| 2 | configuration, selection or setup failure (before any turn ran) |
| 75 | quota or rate limit (`QUOTA_EXIT`); the turn's `error` category is the existing `rate_limited` |
| 130 | interrupt (Ctrl-C) |

## Envelope JSON Schema

The schema validates every stdout line: event envelopes, `exec.notice` and
`exec.result`.

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://coco.local/schemas/exec-json-v1.json",
  "title": "coco exec --json line",
  "oneOf": [
    {"$ref": "#/$defs/event"},
    {"$ref": "#/$defs/notice"},
    {"$ref": "#/$defs/result"}
  ],
  "$defs": {
    "event": {
      "type": "object",
      "required": ["v", "seq", "ts", "type", "kind", "data"],
      "additionalProperties": false,
      "properties": {
        "v": {"const": 1},
        "seq": {"type": "integer", "minimum": 1},
        "ts": {"type": "string", "format": "date-time"},
        "type": {"type": "string", "minLength": 1},
        "kind": {"type": "string", "minLength": 1},
        "data": {"type": ["object", "null"]}
      }
    },
    "notice": {
      "type": "object",
      "required": ["v", "type", "data"],
      "additionalProperties": false,
      "properties": {
        "v": {"const": 1},
        "type": {"const": "exec.notice"},
        "data": {
          "type": "object",
          "required": ["text"],
          "additionalProperties": false,
          "properties": {"text": {"type": "string"}}
        }
      }
    },
    "result": {
      "type": "object",
      "required": ["v", "type", "ok", "exit_code", "session"],
      "additionalProperties": false,
      "properties": {
        "v": {"const": 1},
        "type": {"const": "exec.result"},
        "ok": {"type": "boolean"},
        "exit_code": {"type": "integer"},
        "session": {"type": "string"},
        "reply": {"type": "string"},
        "error": {
          "type": "object",
          "required": ["category", "text"],
          "additionalProperties": false,
          "properties": {
            "category": {"type": "string"},
            "text": {"type": "string"}
          }
        }
      }
    }
  }
}
```

## Approval and policy

`coco exec` installs the same refusing approval seat as line mode: there is
no interactive prompt. A tool the loop's policy marks `ask` (or a review that
escalates to `ask`) is refused and the refusal becomes the tool call's result
text; read-only tools and `allow`-policy tools run as usual.
