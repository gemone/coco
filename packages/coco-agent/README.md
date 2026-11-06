# coco-agent

The agent application over the coco core: a tool-round loop with permissions
and approvals, a chat front, and a chat command -- all wired in as extensions
the core never imports.

- `agent-loop` provides this application's own `Loop` protocol as `"simple"`
  and requires `Model`. One turn: model calls and tool rounds until a plain
  reply. Each round resolves every tool call in order -- permission policy,
  argument parsing, the approval gate, one call at a time -- then runs the
  approved calls together; results land in the session in call order. The
  `[agent-loop]` config section sets `max_rounds` (default 25) and per-tool
  `permissions` (`allow` / `ask` / `deny`; an unlisted read-only tool behaves
  as `allow`, the rest as `ask`). The turn emits `TURN_STARTED`,
  `TOOL_STARTED`, `TOOL_FINISHED` and `TURN_FINISHED` on one causal chain.
- `ChatUI` provides `Gate` and `Console`. On a tty the front is a Textual app
  on its own thread, laid out as the Rail design in `docs/tui-design.md`:
  gutter-aligned blocks, the framed editor, and a two-line status block under
  it naming the selected config (or `(no model selected)`) and wire model
  beside the turn state -- the second line carries a fold hint only while one
  applies. Each tool call is one rail line that settles in place, `ctrl+t`
  folds the latest result, and approvals appear in a y/n overlay. ctrl+c cancels the in-flight turn, ctrl+d quits.
  Everywhere else it is line mode: stdin lines, no prompt surface, approvals
  refused. The driver injects it through `run_session`'s `extra` parameter,
  which registers it under the driver's own key and distribution name.
- No configuration default exists: the session selects a config explicitly.
  `/menu` opens the unified menu -- an inline panel docked above the editor:
  the active provider's named configs (a pick sends `/model`), each installed
  provider's static preset catalogue
  (`FacadePlugin.presets`, read by discovery without setup -- see the provider
  packages), add-model and provider rows. With nothing configured the menu is
  the first surface of a chat session, and line mode says the echo model is a
  stand-in rather than a configured choice. The add form writes the provider's
  config section and the encrypted credential, then ends the session naming
  the profile the CLI restart loop comes back with and the new config it
  selects -- a provider switch is a fresh assembly, not a hot swap. Choosing
  a preset only prefills the form; the key is optional when the provider
  already has a stored credential.
- Slash commands: the front intercepts `/menu` itself, the drive dispatches
  its own `/model` and `/quit`, and every plugin command contributed through
  the `commands` extension point (`coco.api.commands`, base
  `CommandPlugin`). The bundled `agent-commands` plugin supplies `/tools`;
  a third-party plugin adds commands the same way. In the TUI a bare
  `/word` opens a completion panel above the editor: rows read
  `/name  summary`, the list filters by prefix, up/down move the highlight,
  tab or enter accepts the highlighted name into the editor (a second enter
  submits), escape closes. Line mode has no panel; `/menu` there says the
  menu is a terminal feature.
- `agent-echo` provides `Model` as `"echo"` -- the reference implementation
  that needs no network. Real providers are their own distributions:
  `coco-provider-openai` (Chat Completions and Responses) and
  `coco-provider-anthropic` (Messages).
- Tools come from the `coco-tools` distribution. The loop aggregates the
  `tools` extension point (`coco.api.tools`) fresh each round, so a
  third-party toolset joins the same way.

`coco chat` -- a `coco.commands` entry point the core CLI discovers at
startup -- drives the session: each line is one turn, `/model <name>`
selects one of the provider's named configs, `/tools` (a plugin command)
lists the aggregated toolset, `/quit` leaves. A message sent before any
selection reports that no model is selected and runs no turn; a bare
`/model` prints the usage line. The bundled `agent` profile lists the tools,
loop, echo and built-in commands plugins; the provider packages bundle
profiles of their own (`coco chat -p openai`).
