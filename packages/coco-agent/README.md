# coco-agent

The agent application over the coco core: a tool-round loop with permissions
and approvals, a chat front, and a chat command -- all wired in as extensions
the core never imports.

- `agent-loop` provides this application's own `Loop` protocol as `"simple"`.
  The driver hands each turn the selected `Model` adapter and its resolved
  `ModelSpec`; the loop stores neither. One turn: model calls and tool rounds
  until a plain reply. Each round resolves every tool call in order -- permission policy,
  argument parsing, the approval gate, one call at a time -- then runs the
  approved calls together; results land in the session in call order. The
  `agent-loop` section of `config.yaml` sets `max_rounds` (default 25) and
  per-tool `permissions` (`allow` / `ask` / `deny`; an unlisted read-only tool
  behaves as `allow`, the rest as `ask`). The turn emits `TURN_STARTED`,
  `ASSISTANT_REASONING`, `ASSISTANT_DELTA`, `ASSISTANT_FINISHED`,
  `TOOL_STARTED`, `TOOL_FINISHED` and `TURN_FINISHED` on one causal chain.
  Every model call streams: the loop buffers reasoning and body fragments
  separately, flushes the pending buffer when the kind switches, and coalesces
  each kind at 64 characters or 100 ms into `ASSISTANT_REASONING` or
  `ASSISTANT_DELTA` events (each kind's first fragment goes out at once). A
  call closes with one `ASSISTANT_FINISHED` carrying the authoritative reply --
  empty on failure or cancel -- while `TURN_FINISHED` keeps the turn's `reply`.
  The loop always passes `on_delta`, so a third-party `Model` implementation's
  `complete` must accept the keyword.
- `ChatUI` provides `Gate` and `Console`. On a tty the front is a Textual app
  on its own thread, laid out as the Rail design in `docs/tui-design.md`:
  gutter-aligned blocks, the framed editor, and a two-line status block under
  it. The left slot names the active model as `provider / model (wire id)`
  (`no model selected` when none is), the right slot the turn state; the
  second line carries a fold hint only while one applies. Each tool call is
  one rail line that settles in place, `ctrl+t` folds the latest result or
  thinking block, and approvals appear in a y/n overlay. ctrl+c cancels the
  in-flight turn, ctrl+d quits. Reasoning streams as dim plain text and
  auto-folds to a `thinking · N chars` summary once the body starts or the call
  finishes; agent replies
  stream as live Markdown and finalize from the authoritative reply. Everywhere
  else it is line mode: stdin lines, no prompt surface, approvals refused; each
  body delta is written as it arrives, the line closes when the model call
  finishes, and reasoning stays off stdout. The driver injects it through
  `run_session`'s `extra` parameter, which registers it under the driver's own
  key and distribution name.
- Selection is explicit. `coco chat` injects every installed `Model` adapter
  the profile does not already list, so one session can switch across
  configured providers without restarting the assembly. With nothing
  configured the menu is the first surface of a chat session.
- `/menu` opens the unified menu -- an inline panel docked above the editor.
  Rows are every configured model as `provider / model (wire id)`, the active
  one marked `← current`, then one `add model · <provider>` row per provider,
  then `add provider…`. Choosing a model sends `/model provider/model`; the
  menu closes and the session continues.
- The add form is one modal. For an existing provider it asks the model name,
  wire id and optional `key=value,...` request parameters; for a new provider
  it also asks the provider name, `type`, base URL (optional) and secret name
  (optional). `type` must name a discovered adapter. Saving rewrites the
  configuration layer that defines the provider whole -- the user file for a
  new provider, the project file when the provider lives there -- keeps the
  sections it does not own, writes no credential value, refreshes the
  catalogue, and selects the new model in place. Values go to
  `credentials.yaml` through `coco secret set <name>`; the form records only
  the name.
- A model entry in `config.yaml` carries exactly `id`, `params` and `meta`.
  `params` is the only request-parameter table: adapters forward it under the
  wire names and reject the keys they build themselves (`model`, `messages`,
  `input`, `tools`, `timeout`, `extra_body`, `stream`). `meta` is free-form
  metadata, never sent to an adapter; `ModelChoice.meta` carries it. An unknown
  entry key is a `CatalogueError`, as is a missing `id`.
- `state.yaml`, beside `config.yaml`, remembers the last `provider/model` in
  `chat.model`. Startup restores it when the catalogue still resolves it; a
  selection that no longer exists is cleared and the menu opens; an
  unparseable catalogue is reported and the entry is kept. Line mode has no
  menu: `/menu` there says the menu needs the terminal front, and selection
  uses `/model <provider>/<model>`.
- Slash commands: the front intercepts `/menu` itself, the drive dispatches
  `/model <provider>/<model>`, `/reload` and `/quit`, and every plugin command
  contributed through the `commands` extension point (`coco.api.commands`,
  base `CommandPlugin`). The bundled `agent-commands` plugin supplies
  `/tools`; a third-party plugin adds commands the same way. In the TUI a bare
  `/word` opens a completion panel above the editor: rows read
  `/name  summary`, the list filters by prefix, up/down move the highlight,
  tab or enter accepts the highlighted name into the editor (a second enter
  submits), escape closes. Line mode has no panel; `/menu` there says the
  menu is a terminal feature. `/model` with no argument prints the usage
  line. `/reload` re-reads configuration and the credential cache without
  re-solving the assembly; a selection that still resolves survives, one that
  does not is cleared with a report.
- `agent-echo` provides `Model` as `"echo"` -- the reference implementation
  that needs no network. The bundled `echo` profile assembles it for tests and
  development; the add-provider `type` list never offers `echo`. Real providers
  are their own distributions: `coco-provider-openai` (Chat Completions and
  Responses) and `coco-provider-anthropic` (Messages).
- Tools come from the `coco-tools` distribution. The loop aggregates the
  `tools` extension point (`coco.api.tools`) fresh each round, so a
  third-party toolset joins the same way.

`coco chat` -- a `coco.commands` entry point the core CLI discovers at
startup -- drives the session: each line is one turn, `/model
<provider>/<model>` selects a configured model, `/reload` re-reads
configuration and credentials, `/tools` (a plugin command) lists the
aggregated toolset, `/quit` leaves. A message sent before any selection
reports that no model is selected and runs no turn. The bundled `agent`
profile lists the tools, loop and built-in commands plugins; `echo` adds the
echo adapter; the provider packages bundle profiles of their own
(`coco chat -p openai`).
