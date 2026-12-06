# coco-context

The system-context plugin for coco: what the model is told before the
conversation starts.

The contract (`coco.api.hooks.SystemSpec.system_context`) is composition: any
number of plugins contribute one fragment each, and the loop joins the
non-`None` fragments into `ModelSpec.system` for the turn. This plugin's
strategy is two sources -- the standing instructions that say what the agent
is for, and the project's own instructions, read from `AGENTS.md` and
`CLAUDE.md`.

The files are re-read every turn, so an edit takes effect on the next turn
without a restart, and a file that cannot be read is skipped rather than
failing the turn. There is no session message involved: the system prompt is
per-call state on the spec, so nothing about it is persisted or replayed.

Discovery walks from the working directory up to the filesystem root. At each
directory, every configured name is read if it exists; outer directories come
first, so a file in the working directory lands last and the most specific
instructions are nearest the conversation. A path already read is never read
twice. The character budget is spent in that order; the file that crosses it
is cut with a `…(clipped)` note and the rest are dropped.

The adapter maps the assembled text to its wire slot: Anthropic's top-level
`system` parameter, a leading system message on Chat Completions, and
`instructions` on the Responses API. Empty means the request carries none.

## Configuration

```yaml
context:
  files: [AGENTS.md, CLAUDE.md]   # names looked for at each directory
  max_chars: 20000                # cap across the files; 0 keeps everything
  instructions: ""                # extra text after the standing instructions
```

`instructions` is the place for deployment-specific rules that do not belong
in a repository file. The section is declared as a struct (`ContextConfig`,
what `coco explain context` prints): every file name is a non-empty string,
`max_chars` is at least 0, and a value that fails is a configuration error
naming the field. An empty `files` list reads no project file.

The standing instructions include the working directory, so the model knows
where it is running. They are deliberately short; the repository's files are
where a project states its own rules.
