# coco-skill

The skill plugin for coco: reusable task instructions that stay out of the
context until a task calls for them.

A skill is a directory holding a `SKILL.md`. The file's name and description
ride the system prompt as a one-line catalogue entry; its body enters the
context only when the skill is loaded. That is progressive disclosure: the
model sees an index every turn and pays for one body when it decides the task
matches.

## Format

```markdown
---
name: pdf                       # optional; defaults to the directory name
description: Read PDF text and tables. Use when the user mentions PDF or needs a table extracted.
license: MIT                    # ignored
allowed-tools: Read             # ignored
---
The instructions. `$ARGUMENTS` is replaced when the caller passes arguments;
relative paths resolve against the skill directory.
```

`name` must be a non-empty string without `/`. `description` is required and
is folded onto one line. Every other top-level key is ignored, so a Claude
Code skill directory can be used as it is.

A file whose frontmatter is invalid -- unclosed `---`, invalid YAML, a missing
description, a bad name -- is skipped and reported once as an `ERROR` event
(`category: skill`) naming the file and the reason. A directory without a
`SKILL.md` is not a skill and is ignored in silence.

## Sources

| Source | Where | Default |
| --- | --- | --- |
| Global skills | `<config home>/<dir>/<name>/SKILL.md` | `skills` |
| Project skills | `<working directory>/<dir>/<name>/SKILL.md` | `.agents/skills` |

Each list is scanned in order, and each root's subdirectories in directory-name
order. Global roots come first, then the project's. A later skill of the same
name replaces an earlier one, so a project skill shadows the operator's
namesake and a later root shadows an earlier one. An absolute root stands as
written; an empty list closes its source. `include` whitelists directory names
and `ignore` subtracts them, both fnmatch and both applied to the directory
name.

## Invocation

The catalogue is `SystemSpec.system_context`'s fragment. It is the model's
index, sorted by skill name, and is re-read every turn. A body queued by
`/skill` joins the same fragment on the issuing session's next turn; a body
queued for one session is never delivered to another.

The `skill` tool (contributed through `ToolsSpec.tools`; the implementation
declares only the session, which it needs to attribute the load) loads one
body by name. Its result is
headed `# skill: <name>` and `base: <directory>`, so the model can resolve the
relative paths the instructions mention. `read_only` keeps the call out of the
review and approval paths. The body is capped, and `$ARGUMENTS` is filled only
when the call passes a non-empty argument string.

The operator has two commands (`CommandsSpec.commands`): `/skills` lists every
skill with its `SKILL.md` path, and `/skill <name> [arguments]` loads a body
into the next turn's system fragment of the active session (the `Skill`
resource `load` action does the same). The command reads the body itself, so
the hook stays pure memory; the fragment renders it once for that session, it
rides every call of that turn -- retries included -- and it never reaches the
ledger or the session store.

Every successful load emits one `skill.loaded` event (a plugin event, not a
core kind): `{name, path}`, plus `session` when a turn's tool made the call.
`/skill` is the operator's door and carries no session. Emitted inside a
turn, the event inherits that turn's trace (`<session>:turn-N:<token>`), so a
consumer can join `(trace_id, session)` to `TURN_FINISHED` and `GUARD`. The
event is best-effort: a bus that refuses never costs the load.

## Quality check

`/skills check` reports an advisory rubric per skill, leaving `/skills` and the
catalogue untouched. Three dimensions are checked, each for a body of at least
200 characters (a shorter body is not judged):

- a failure mechanism -- the body says where the task goes wrong;
- an executable remedy -- a command, code block or numbered step;
- a high-risk action -- the body names the dangerous action, and says what to
  do instead.

The result is cached with the parse by `(path, mtime, size)`, so an unchanged
file is judged once. A body under 200 characters is reported as not judged,
and a file that cannot be read or parsed is named as such rather than shown as
clean. A missing dimension is advice, never a refusal: the skill
still lists and loads, and no `ERROR` is emitted for it.

## Configuration

```yaml
skill:
  project_dirs: [.agents/skills]   # relative to the working directory; absolute honored
  global_dirs: [skills]            # relative to the config home; absolute honored
  include: []                      # directory-name whitelist
  ignore: []                       # directory-name blacklist, after include
  max_chars: 4000                  # catalogue entry lines, heading and preamble aside
  description_chars: 200           # one entry's description, whitespace folded
  max_body_chars: 40000            # one loaded body
```

An empty list closes its source. A character cap of `0` keeps everything; the
catalogue budget spends its lines in order and cuts the line that crosses it,
dropping the rest. The section is declared as a struct (`SkillConfig`, what
`coco explain skill` prints): each cap is at least 0, and a value that fails
is a configuration error naming the field.

Install it by listing `skill` in a profile.
