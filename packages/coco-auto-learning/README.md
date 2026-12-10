# coco-auto-learning

Durable project memory, learned from the session records already lying around
the working tree.

The plugin reads other agents' local conversations — Claude Code transcripts,
OpenCode's database, optionally shell history — plus the operator's own turns.
A deterministic pass stores what people said; an optional model pass distills
the durable part into `.agents/coco/memory.md`. At the start of a later
session, the compiled memory is registered into the conversation as history:
the model starts the work already knowing what earlier sessions settled.

## What it writes

Everything lives under one root, `.agents/coco` by default (relative to the
working tree, so it travels with the repository):

| File | Contents |
| --- | --- |
| `memory.md` | The compiled memory: `decisions`, `conventions`, `preferences`, `facts`, one bullet per note. Plain markdown; edit it freely, and commit it if the project wants shared memory. |
| `records.jsonl` | Every learned slice, one line each, bounded to the newest `max_records`. Carries a stable id, so a re-scan never duplicates a record. Gitignored by the plugin. |
| `state.json` | Adapter cursors, the summary cursor and the last summary time. Gitignored by the plugin. |

Credentials are redacted from every record and from every model-written note
before either lands. The plugin never writes outside its root.

## Sources

| Source | Where | Notes |
| --- | --- | --- |
| `claude` | `<claude_dir>/<encoded cwd>/*.jsonl` (default `~/.claude/projects`) | User and assistant text only; sidechains, meta entries, tool results and injected scaffolding are skipped. |
| `opencode` | `<opencode_db>` (default `~/.local/share/opencode/opencode.db`) | Sessions whose `directory` is the working tree. Opened read-only. |
| `shell` | `shell_history` files (default empty) | Command lines only. Shell history has no working directory, so this source is opt-in. |

Each source is incremental: a scan reads from the previous cursor and commits
the new one only after the records are on disk.

## The model pass

Set `auto-learning.summarize.model` to a wire id and name the adapter with
`type` (default `openai`). The pass reads the unsummarized records plus the
current memory, and returns four markdown sections. Initialization happens
once: at session start when `on_start` is set (throttled across sessions by
`min_interval_seconds`), or when `/learn` asks. A running session never
re-scans on its own; after initialization it uses only the generated memory.

Effort is provider-defined: `summarize.effort` is passed through as
`reasoning_effort` exactly as written; extra request parameters go in
`summarize.params`.

## Registration into history

`HistorySpec.history_messages` is the seam. When the ledger does not yet
carry the memory frame, the compiled memory enters as one `Message.context`
after the operator's request; the transcript marks it agent-authored, and one
`history.registered` event audits it. Registered messages are ordinary history
from then on — persisted with the turn, folded by compaction.

## Commands

| Command | Effect |
| --- | --- |
| `/learn` | Initialize now: scan the sources and distill; report what was added. |
| `/learn <text>` | Record a decision immediately and register it with the next message. |
| `/memory` | Show the compiled memory. |

## Configuration

```yaml
auto-learning:
  root: .agents/coco
  sources: [claude, opencode]
  shell_history: []            # e.g. [~/.zsh_history]; opt-in
  register: true
  capture_session: true
  summarize:
    type: openai               # registered Model adapter
    model: ""                  # wire id; empty = capture only
    url: ""
    secret_name: ""
    effort: ""                 # forwarded as reasoning_effort
    on_start: true
    min_interval_seconds: 3600
```

Run `coco explain auto-learning` for every field and its default.

## Design notes

- Capture and distillation are separate: without a model the plugin still
  records decisions and the history hook still works.
- Initialization happens once per session — at startup or on `/learn` — and a
  running session never re-scans. After initialization the conversation uses
  only the generated memory.
- Initialization absorbs every failure and reports it as an
  `auto-learning.failed` event; a broken learner never stops the agent.
- The model pass is non-streaming on purpose: a background summary must not
  paint over the front's live turn.
- Two live sessions on one root share the record log safely: lines append and
  record ids dedupe. The cursor file is last-writer-wins, so a concurrent
  session may re-scan the same tail and store nothing new.
- `COCO_AUTO_LEARNING=0` makes the plugin inert for the process: no scan, no
  capture, no registration. Sandboxes, CI and the test suite use it so a run
  never reads real transcripts or writes into the working tree.
