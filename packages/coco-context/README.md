# coco-context

The system-context plugin for coco: what the model is told before the
conversation starts.

The contract (`coco.api.hooks.SystemSpec.system_context`) is composition: any
number of plugins contribute one fragment each, and the loop joins the
non-`None` fragments into `ModelSpec.system` for the turn. This plugin's
fragment is the standing instructions that say what the agent is for, followed
by the deployment's own `instructions` text when one is configured. Two
standing briefs ship: `default`, the work-style instructions, and `minimal`,
the mechanics alone. The guidance files -- the project's and the operator's
`AGENTS.md` / `CLAUDE.md`, the instruction directories -- are the
`coco-instruction` plugin's fragment, listed beside this one in the `agent`
and `code` profiles.

There is no session message involved: the system prompt is per-call state on
the spec, so nothing about it is persisted or replayed.

The adapter maps the assembled text to its wire slot: Anthropic's top-level
`system` parameter, a leading system message on Chat Completions, and
`instructions` on the Responses API. Empty means the request carries none.

## Configuration

```yaml
context:
  variant: default                # default | minimal
  instructions: ""                # extra text after the standing instructions
```

`instructions` is the place for deployment-specific rules that do not belong
in a guidance file, and it is appended to either variant.

`variant: minimal` replaces the work-style brief with the mechanics alone:
the agent's identity, the working directory, how a tool call and its result
behave on the wire, and where the turn ends. It states no work style and no
tool-choice rule, and carries no runtime reminder; a deployment that picks it
supplies those itself, in `instructions` or a guidance file.

The section is declared as a struct (`ContextConfig`,
what `coco explain context` prints): `instructions` is text, `variant` is one
of the two names, and a value that fails is a configuration error naming the
field. `files` and `max_chars` are not keys of this section: a configuration
still carrying them fails validation naming the unknown field. The guidance
files and their budget are the `instruction` section's (`project_files`,
`max_chars`).

The standing instructions include the working directory, so the model knows
where it is running. They are deliberately short; a project states its own
rules in the guidance files the `instruction` plugin reads.
