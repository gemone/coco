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
  on its own thread, laid out as the Rail design in `docs/tui-design.md`: a
  context ribbon naming the provider, config and wire model beside the turn
  state, a block transcript where each tool call is one rail line that
  settles in place, `ctrl+t` folding the latest result, and a y/n approval
  overlay. ctrl+c cancels the in-flight turn, ctrl+d quits. Everywhere else
  it is line mode: stdin lines, no prompt surface, approvals refused. The
  driver injects it through `run_session`'s `extra` parameter, which
  registers it under the driver's own key and distribution name.
- Tab toggles the unified menu -- an inline panel docked above the editor,
  opened also by the `/menu` line: the active provider's named configs (a
  pick sends `/model`), each installed provider's static preset catalogue
  (`FacadePlugin.presets`, read by discovery without setup -- see the provider
  packages), add-model and provider rows. With nothing configured the menu is
  the first surface of a chat session, and line mode says the echo model is a
  stand-in rather than a configured choice. The add form writes the provider's
  config section and the encrypted credential, then ends the session naming
  the profile the CLI restart loop comes back with -- a provider switch is a
  fresh assembly, not a hot swap. Choosing a preset only prefills the form;
  the key is optional when the provider already has a stored credential.
- `agent-echo` provides `Model` as `"echo"` -- the reference implementation
  that needs no network. Real providers are their own distributions:
  `coco-provider-openai` (Chat Completions and Responses) and
  `coco-provider-anthropic` (Messages).
- Tools come from the `coco-tools` distribution. The loop aggregates the
  `tools` extension point (`coco.api.tools`) fresh each round, so a
  third-party toolset joins the same way.

`coco chat` -- a `coco.commands` entry point the core CLI discovers at
startup -- drives the session: each line is one turn, `/model <name>`
switches to one of the provider's named configs, `/tools` lists the
aggregated toolset, `/quit` leaves. The bundled `agent` profile lists the
tools, loop and echo plugins; the provider packages bundle profiles of their
own (`coco chat -p openai`).
