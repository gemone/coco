# coco-instruction

The instruction plugin for coco: the guidance the model is told -- standing
files in the system prompt, and a triggered instruction injected once.

Two contracts, one body of files. `SystemSpec.system_context` is composition:
any number of plugins contribute one fragment each, and the loop joins the
non-`None` fragments into `ModelSpec.system` for the turn. This plugin's
fragment is every guidance file it finds. `TurnNotesSpec.turn_notes` is the
one-shot channel: the loop consults it before every model call with the
previous round's executed calls, and stages the returned text as a human
message that call alone sees -- it never reaches the ledger or the session
store.

## Sources

| Source | Where | Default |
| --- | --- | --- |
| Global files | `<config home>/<name>` | `AGENTS.md` |
| Project files | each directory from the working directory up to the filesystem root | `AGENTS.md`, `CLAUDE.md` |
| Global instruction directory | `<config home>/<dir>/*.md` | `instruction` |
| Project instruction directory | `<working directory>/<dir>/*.md` | `.agents/instruction` |

The fragment reads them in that order: global files, then the project files
with outer directories first (so the working directory's own file lands
last), then the two directories' files in file-name order. Every section is
headed `# from <path>`, so the model can tell which file a rule came from.
The files are re-read every turn, so an edit takes effect on the next turn; a
file that cannot be read is skipped rather than failing the turn.

The named files are plain text. Only the directories' `*.md` files carry
frontmatter.

## Frontmatter

```markdown
---
on:                        # the triggers: keys AND, a list OR; omitted = standing
  tool: read_file          # exact tool name, or a list
  path: "docs/**/*.md"     # fnmatch against the call's path argument
  command: "\bpytest\b"    # regular expression against the command argument
  error: "exit 2"          # regular expression against the previous round's results
  model: "glm"             # regular expression against the model id
target: auto-review        # optional: the plugin the guidance belongs to (an annotation)
once: true                 # optional: one shot per session
---
The guidance itself.
```

- Without `on:`, the file is standing guidance: in the fragment every turn.
- With `on:` and no `once`, the instruction joins the fragment from the turn
  after its triggers first matched, and stays for the session.
- With `once: true`, the text rides the next model call as
  `[instruction <stem>]` (or `[instruction <stem> → <target>]`), then is
  spent for the session. A restart re-arms it.

A file whose frontmatter is invalid -- an unknown key, a list where a string
is required, a regular expression that does not compile -- is skipped and
reported once as an `ERROR` event (`category: instruction`) naming the file
and the reason. An empty body contributes nothing.

## Configuration

```yaml
instruction:
  project_files: [AGENTS.md, CLAUDE.md]
  project_dir: .agents/instruction
  global_files: [AGENTS.md]
  global_dir: instruction
  include: []          # file-name whitelist for the directories' scan
  ignore: []           # file-name blacklist, every source
  max_chars: 20000     # the fragment's total; 0 keeps everything
  max_notes: 3         # one-shot instructions per model call
```

An empty list or string closes its source: `project_files: []` reads no
project file, `project_dir: ""` scans no directory. `ignore` patterns are
fnmatch and subtract file names from every source; `include` whitelists the
directories' scan alone. The section is declared as a struct
(`InstructionConfig`, what `coco explain instruction` prints): `max_chars`
is at least 0 and `max_notes` at least 1, and a value that fails is a
configuration error naming the field.

Install it by listing `instruction` in a profile. The `agent` and `code`
profiles list it: the guidance fragment is delivered after `context`'s base
prompt and, in `code`, after the persona fragment, so it reads as the last
word before the conversation.
