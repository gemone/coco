# coco

A coding agent framework: a **core** plus plugins.

The core does one job: host an event loop and define the interfaces plugins
build on. It contains no agent behaviour — no agent loop, no model provider, no
tools, no UI. Those arrive as separately installed plugins.

The criterion, used everywhere:

> If a thing needs a mechanism to exist before a plugin can do it, that mechanism
> is core. Otherwise it is a plugin.

## Current state

The core is complete and ships no plugins, so an empty assembly is the normal
case for it, and it is a success:

```
$ coco explain -p default
profile: default
order: 0 plugin(s)
selected:
  (none)
```

The tree also carries plugin distributions — an agent application, a toolset,
model providers, and workflow plugins — but they are plugins like any third-party
one: each registers in `coco.plugins`, and the
core never imports them. `coco doctor` therefore sweeps both shapes at once:

```
$ coco doctor
agent: ok (11 plugin(s))
anthropic: ok (4 plugin(s))
code: ok (13 plugin(s))
default: ok (0 plugin(s))
echo: ok (10 plugin(s))
openai: ok (4 plugin(s))
openai-responses: ok (4 plugin(s))
state home /home/you/.local/state/coco: ok
data home /home/you/.local/share/coco: ok
```

`coco run` assembles the profile, hosts the event bus until it settles, and tears
down whatever the plugins registered.

| | |
|:---|:---|
| core | configuration, discovery, profiles, resolution, context, event bus |
| runtime | assembly sequence, rollback, shutdown, event-loop host |
| plugins | none in `coco` itself — a plugin is any distribution registering in `coco.plugins`; the tree's own are `coco-agent`, `coco-tools`, `coco-provider-openai`, `coco-provider-anthropic`, `coco-instruction`, `coco-skill`, `coco-browser`, `coco-auto-learning`, `coco-meter`, `coco-sessions`, `coco-history`, `coco-compaction`, `coco-context`, `coco-clock`, `coco-code-agent`, `coco-auto-review`, `coco-work-guard`, `coco-trace`, `coco-monitor`, `coco-notebook` |
| cli | `ls` / `explain` / `doctor` / `run` / `secret`, plus app commands discovered in `coco.commands` (`coco agent`, `coco chat`, `coco exec`) |

`coco ls`, `explain` and `doctor` answer "what would run" without running any
plugin's `setup`. Discovery does import plugin modules to read their
declarations.

## Layout

```
packages/
  coco-api/     the contract surface; its own distribution, and the only coco
                module a plugin may import
  coco/         core, runtime, the CLI, the bundled default profile
  coco-agent/   plugin: agent loop, shared front kernel, chat front (TUI / line mode), chat command
  coco-tools/   plugin: read_file / read_document / write_file / edit_file /
                run_command / task / glob / grep / shell_help, plus the web
                tools (web_fetch / web_search)
  coco-provider-openai/     plugin: Chat Completions + Responses adapters
  coco-provider-anthropic/  plugin: Messages adapter
  coco-instruction/         plugin: the guidance files (AGENTS.md / CLAUDE.md, the
                instruction directories) in the system prompt, and a triggered
                instruction injected once per session
  coco-skill/               plugin: a catalogue of skills in the system prompt;
                the skill tool loads one skill's instructions on demand
  coco-browser/             plugin: the browser tool — a headless Chromium over
                Playwright/CDP for opening pages, evaluating against the live
                DOM and reading console errors
  coco-auto-learning/       plugin: project memory — captures the operator's
                turns under .agents/coco, distills them with an optional model,
                and registers the memory into the conversation
  coco-meter/               plugin: a Model facade that counts Message.usage
                and a read-only meter tool reporting the running tally
  coco-sessions/            plugin: the session store — every conversation lands on
                disk as one JSONL turn log, folded back on load
  coco-history/             plugin: each session's input ring (PromptHistory), keyed
                on the session lifecycle
  coco-compaction/          plugin: compaction — a model-written summary stands in
                for the old turns, the last few kept verbatim
  coco-context/             plugin: the base system-context fragment (basic
                instructions plus configured appended text)
  coco-clock/               plugin: delivers the current local time as a
                call-time note through `turn_notes`
  coco-code-agent/          plugin: the coding persona fragment and the `code`
                profile that ships it
  coco-auto-review/         plugin: a model judge reviewing tool calls before the
                gate
  coco-work-guard/          plugin: a nudge or a stop when a turn repeats itself or
                overruns its budget
  coco-trace/               plugin: records every bus event as one JSONL trace line,
                kept apart from the session ledger
  coco-monitor/             plugin: a supervising Model adapter that reviews a
                give-up reply and hands back a direction
  coco-notebook/            plugin: structured read/edit of Jupyter notebooks —
                notebook_read and notebook_edit over the parsed cell list
```

Every distribution shares the `coco/` namespace as a PEP 420 implicit namespace
package, so `coco-api` can be installed and released independently of the
application, and each plugin depends on the contract alone (or, for
`coco-agent`, on the application surface it drives).

## Try it

```bash
uv sync
uv run coco ls                          # what was discovered
uv run coco doctor                      # solve every profile, probe homes and secrets, run none
uv run coco explain -p default          # what would be assembled, and in what order
uv run coco run -p default              # assemble, host the bus, shut down
uv run coco explain -p echo             # the tool loop, wired to the offline echo model
uv run coco explain work-guard          # a plugin's configuration: fields, defaults, constraints, your values
uv run coco chat -p echo                # print mode: one turn per stdin line, reply on stdout
uv run coco exec --json -p echo "hi"    # headless one-shot: NDJSON events on stdout
```

The bundled `default` profile lists no plugins. That is the point: it is how the
claim "the core holds no business capability of its own" stays checkable, even
with the plugin distributions installed beside it.

Configure a real provider by writing `provider:` sections into `config.yaml`,
store keys with `coco secret set <name>`, then `coco agent` picks the model with
`/model` (bare opens the menu in the terminal; `/model <provider>/<model>`
works in either entry). `--model <provider>/<model>` on `agent` or `chat` and
`COCO_MODEL=<provider>/<model>` pick the model for one run without touching the
remembered state, and the three home variables
(`COCO_CONFIG_HOME`, `COCO_STATE_HOME`, `COCO_DATA_HOME`) relocate the
configuration, state and data trees; together they let several runs, each with
its own model, work side by side.

## Gates

```bash
uv run pytest                            # tests
uv run ruff check packages tests         # style
uv run pyright                           # types
uv run lint-imports                      # layering contracts
```

CI runs all four gates (`ruff`, `pyright`, `lint-imports`, `pytest`) on Linux
and the full suite on macOS and Windows; Windows also runs a `coco doctor`
smoke under the platform's PowerShell shell. On Windows the shared test fixture
pins the bash contract through Git Bash (`COCO_SHELL=bash`), while
PowerShell-specific tests cover that family.

## Docs

- [docs/architecture.md](docs/architecture.md) — the core and the packages around
  it, with a flow diagram
- [docs/tui-design.md](docs/tui-design.md) — the terminal chat front's layout
- [docs/exec-json.md](docs/exec-json.md) — `coco exec --json`: the NDJSON event
  stream, result line, exit codes and envelope schema
- [packages/coco-api/README.md](packages/coco-api/README.md) — what a plugin may
  import
- [packages/coco-agent/README.md](packages/coco-agent/README.md) — the agent
  application, its loop, and its chat surface

## The one interesting decision

The event bus is a single queue and a single loop. `emit` only ever enqueues, so
a handler that emits does not recurse into delivery — its event lands behind the
current one. Stack depth stays constant however far a cascade runs, and the order
is breadth-first.

That freedom to emit inside a handler is what creates a cycle in the call graph,
so delivery is bounded: a **dispatch budget** catches a net-zero cycle (pop one,
append one — an intake-capacity limit never sees it), and the **intake capacity**
catches a burst. A third bound guards one subscriber falling behind: its
**mailbox capacity**, reported by name so the slow consumer can be found. All
three raise `BusOverflow` naming which bound was hit.
