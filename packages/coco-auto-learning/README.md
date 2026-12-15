# coco-auto-learning

Durable project memory, learned from the conversations coco itself runs in
this tree.

The operator's own turns hold the decisions a project runs on. This plugin
records them under `.agents/coco/` as they arrive and, at the next
initialization, distills the durable part into plain-markdown memory. At the
start of a later session the compiled memory is registered into the
conversation: the model starts the work already knowing what earlier sessions
settled.

Reading other agents' transcripts (Claude Code, OpenCode) is a separate
feature; this plugin learns from coco's own sessions.

## What it writes

Everything lives under one root, `.agents/coco` by default (relative to the
working tree, so each project has its own):

| File | Contents |
| --- | --- |
| `memory.md` | The compiled memory: `decisions`, `conventions`, `preferences`, `facts`, one bullet per note. Plain markdown; edit it freely. The directory's managed ignore hides untracked entries only; an already tracked `memory.md` stays tracked. |
| `records.jsonl` | The operator's captured messages, one explicit-LF line each, bounded to the newest `max_records`. Carries a stable id, so a message is never stored twice. Gitignored by the plugin. |
| `state.json` | The summary cursor and the last summary time. Gitignored by the plugin. |

Credentials are redacted from every record and from every model-written note
before either lands. The plugin never writes outside its root.

The store manages a `.gitignore` inside its own root, as raw bytes with no
UTF-8 decoding, so user rules that are not UTF-8 are preserved exactly. Its
managed block is a pair of marker comments wrapping `*`, so every untracked
entry under the directory, the `.gitignore` itself included, stays out of
`git status`. Only a complete, contiguous block matching that shape is
removed; user content outside the block is kept byte-for-byte. A block is one
opening marker, managed rule lines (`*` and the legacy rules), and a closing
marker. An isolated marker or a marker pair containing user rules is left
alone, and the managed block is appended at the end, after the user rules.
Repeated loads leave the file byte-identical, and multiple complete blocks
collapse to one.

A missing file is created exclusively; if another writer wins that race, its
content is re-read and merged. Any other read failure (permissions, a read-only
mount, another `OSError`) leaves the file untouched — a failed read is never
treated as an empty file — and never fails `load()`. New content is appended
after user rules with one line separator inserted only when needed, using the
file's own newline style; the rest of the file is not reformatted.

Migration: a store directory from an earlier version whose `.gitignore` is
exactly the old unmarked rule list (`records.jsonl`, `state.json`, `*.tmp`)
has that list replaced by the managed block on its next `load()`. If the old
rules are mixed with user rules, both are kept and the managed block is
appended. The plugin writes no project-root `.gitignore`, runs no git command,
and never untracks an already tracked file.

## What it captures

Each turn's human messages are appended to `records.jsonl` as they arrive.
Only human provenance is captured: the plugin's own registered messages are
agent-provenance by construction. A decision recorded explicitly with
`/learn <text>` lands in the log and in `memory.md` immediately.

## The model pass

Set `auto-learning.summarize.model` to a wire id and name the adapter with
`type` (default `openai`). The pass reads the unsummarized records plus the
current memory, and returns four markdown sections. Initialization happens
once: at session start when `on_start` is set (throttled across sessions by
`min_interval_seconds`), or when `/learn` asks. A running session never
re-summarizes on its own; after initialization it uses only the generated
memory.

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
| `/learn` | Initialize now: distill the pending records; report what was added. |
| `/learn <text>` | Record a decision immediately and register it with the next message. |
| `/memory` | Show the compiled memory. |

## Configuration

```yaml
auto-learning:
  root: .agents/coco
  register: true
  capture_session: true
  max_records: 1000
  max_memory_chars: 12000
  summarize:
    type: openai               # registered Model adapter
    model: ""                  # wire id; empty = capture only
    url: ""
    secret_name: ""
    effort: ""                 # forwarded as reasoning_effort
    on_start: true
    min_interval_seconds: 3600
    max_output_tokens: 2400
```

Run `coco explain auto-learning` for every field and its default.

## Design notes

- Capture and distillation are separate: without a model the plugin still
  records decisions and the history hook still works.
- Initialization happens once per session — at startup or on `/learn` — and a
  running session never re-summarizes. After initialization the conversation
  uses only the generated memory.
- Initialization absorbs every failure and reports it as an
  `auto-learning.failed` event; a broken learner never stops the agent.
- The model pass is non-streaming on purpose: a background summary must not
  paint over the front's live turn.
- Two live sessions on one root share the record log safely: lines append and
  record ids dedupe. The cursor file is last-writer-wins, so a concurrent
  session may process the same tail and store nothing new.
- `COCO_AUTO_LEARNING=0` makes the plugin inert for the process: no capture,
  no registration. Sandboxes, CI and the test suite use it so a run never
  writes into the working tree.
