# coco-agent

The agent application over the coco core: a tool-round loop with permissions
and approvals, a chat front, and a chat command -- all wired in as extensions
the core never imports.

- `agent-loop` provides this application's own `Loop` protocol as `"simple"`,
  and a `Toolset` capability as `"simple"` beside it: the loop owns the
  effective toolset, so a listing of the tools shows what the model may call
  rather than what the tool plugins contribute.
  The driver hands each turn the selected `Model` adapter and its resolved
  `ModelSpec`; the loop stores neither. One turn: model calls and tool rounds
  until a plain reply. Each round resolves every tool call in order -- permission policy,
  argument parsing, the approval gate, one call at a time -- then runs the
  approved calls together; results land in the session in call order. The
  `agent-loop` section is declared as `LoopConfig` -- the definition
  `coco explain agent-loop` prints; a value that does not match the declared
  type fails with the field named:

  | field | default | constraint | notes |
  |:---|:---|:---|:---|
  | `max_rounds` | 40 | at least 1 | tool rounds per turn; a reply still wanting tools at the limit gets one closing round without them |
  | `tools_exclude` | `()` | tool names | removes aggregated tools by name; an excluded tool never reaches the model's schema, and a ledger call naming it answers as an unknown tool |
  | `tool_guidance` | true | bool | false leaves the `# tool guidance` fragment out of the system prompt |
  | `permissions` | `{}` | tool -> `allow` / `ask` / `deny` | an unlisted read-only tool behaves as `allow`, the rest as `ask` |
  | `allow`, `deny` | `[]` | a bare string or a `{command, path}` table | shell-command rules; `command` names a head (exact or `:*` prefix), `path` scopes the rule to one directory |
  | `builtin_rules` | true | bool | adds the built-in read-only inspection set to the allow side; false leaves only the configured rules |
  | `strict_final_answer` | false | bool | the loop judges the final reply by its shape (below) |
  | `reply_retries` | 2 | at least 0 | corrective calls one attempt pair may spend on an unusable tool-less reply; every committed round re-arms the budget, 0 closes on the marker at once |
  | `length_continuations` | 2 | at least 0 | continuation calls one attempt pair may spend on a tool-less reply cut at the output limit (`finish_reason="length"`) with a non-empty body; the partial text rides the continuation calls only and the joined text lands once the chain ends (with a marker when the budget is spent); every committed round re-arms the budget, 0 disables continuation |
  | `finish_retries` | 1 | at least 0 | corrective calls the final-answer gate may spend on rejected tool-less replies; every committed round re-arms the budget, 0 disables the gate |
  | `tool_result_chars` | 16000 | at least 0 | clips one tool result into the ledger head-and-tail around a `…(clipped N chars)` marker; 0 disables |
  | `rate_limit_retries` | 4 | at least 0 | waits one model call makes after a rate limit; 0 disables the waits |
  | `rate_limit_base_seconds` | 2.0 | at least 0 | the first wait; each retry doubles it, capped at 60 s |
  | `reply_tool_calls` | 32 | at least 1 | tool calls one reply may carry; a call past the cap does not run -- its result text says so, and the next model call carries a re-plan note |

  The toolset is aggregated fresh each round from every `tools` contributor,
  then filtered by name: `tools_exclude` is the profile's way to remove a
  tool a listed plugin contributes without dropping the plugin, and a name
  nothing contributes is ignored. `tool_guidance` contributors receive the
  effective tool names after the filter, so guidance for a removed tool is
  left out while guidance for the remaining tools stays; when no guidance line
  survives, the `# tool guidance` heading is omitted.

  The shell is the platform's (`coco.api.shells`: bash, PowerShell on Windows),
  or `COCO_SHELL`'s when a session says otherwise -- a family name such as
  `zsh`/`pwsh` or the executable's path, matched on the case-folded basename
  with a trailing `.exe` dropped. An unconfigured PowerShell falls back to
  `pwsh` when `powershell` is missing on any platform; on Windows a configured
  executable is checked against `PATHEXT`, and the PowerShell invocation
  prepends `[Console]::OutputEncoding=[Text.Encoding]::UTF8;` so output decodes
  as UTF-8. The compound command splits quote-aware on its separator row;
  under PowerShell `&` and `.` stay call or dot-source operators, backtick
  escapes and doubled quotes follow PowerShell quoting, a comment starts at
  a token boundary and drops only its own line (later lines still meet the
  rules), `$null`/`2>$null` stream redirects are harmless moves, rules match
  case-insensitively, and each segment also matches in its invoked view -- a
  leading call or dot-source operator and the first token's quotes stripped.
  `python -m
  x` and `uv run python -m x` match the rules by their tool form -- the rules
  see `x` and `uv run x`, deny and allow alike see the raw and the module
  form, and the command that runs and the rule hooks keep what the model
  wrote. The harmless stream moves (`2>&1`, `>/dev/null` and friends; under
  PowerShell `2>&1` and `$null` redirects) are
  stripped from the line before the split and no longer disqualify an allow
  match; a redirect that writes a file, an input redirection (`<`) or a
  substitution still does -- process substitution runs a command. Every
  subcommand must match an allow rule in its own directory, any deny match
  refuses -- deny first, even under an `allow` policy. The built-in set spans
  the read-only inspection heads, git's read-only forms, `uv run
  pytest`/`ruff`, and the type checkers and linters (`pyright`, `mypy`,
  `pylint`, `flake8`, bare and `uv run`); it is convenience, not a security
  boundary. `CommandRuleSpec` hooks answer between the rules and the review.
  `strict_final_answer` makes the loop judge the final reply by its shape:
  several lines, a long explanation, markdown emphasis or code, or a list
  opening each earn one corrective call asking for the bare value. The wrapped
  reply never lands; a correction that comes back unusable keeps it, since the
  wrapped answer still beats a marker. `tool_result_chars` clips one tool
  result into the ledger, keeping its head and tail around a `…(clipped N
  chars)` marker, so a 260k-character HTML dump cannot compound through every
  later round. A reply's calls dedupe and cap before any of them resolves: an
  exact repeat of an earlier call in the same reply, same name and arguments,
  reuses that call's result with a note naming it and never runs again, and
  a call past `reply_tool_calls` does not run either -- the first dropped
  call's result names the cap and the count, the rest a short marker, and the
  next model call carries one line asking for a re-plan. Dropped calls and
  repeats still land as tool messages with a started/finished pair, so the
  ledger stays balanced and the tool trace complete. Before a tool-less reply
  commits, the loop consults the final-answer gate
  (`coco.api.hooks.FinishSpec.review_finish`): a non-empty correction keeps
  the reply out of the ledger, sends the text as a call-time-only prompt, and
  takes another call; `None` accepts. The budget is `finish_retries` per
  attempt pair, and a gate that raises reports an `ERROR` with category
  `finish_gate` and accepts the reply -- fail-open, like the tool review.
  Every close is offered too, with `closing=True`, an empty or unusable reply
  included: a non-None correction rejects the close -- the reply does not
  land, the turn's marker
  (`(round limit reached)` or `(work guard stopped)`) does, and a
  `ROLLBACK {reason: review_rejected}` records the verdict. No repair round
  follows, and `finish_retries: 0` skips the closing consultation. An
  implementation that does not declare `closing` is still consulted for the
  close, because pluggy passes only declared parameters; an implementation
  that does declare it must declare it without a default, since pluggy never
  delivers a defaulted parameter. The
  turn emits `TURN_STARTED` (naming the session and model),
  `ASSISTANT_REASONING`, `ASSISTANT_DELTA`, `ASSISTANT_FINISHED`,
  `TOOL_STARTED`, `TOOL_FINISHED`, `GUARD` and `TURN_FINISHED` on one causal
  chain. A committed `ASSISTANT_FINISHED` names its model and carries the
  call's token counts when reported; a finish that closes a discarded attempt
  keeps the reply alone. `GUARD` reports a turn guard's applied
  `action` (`nudge` or `stop`), its `reason`, and the snapshot counts --
  token totals included -- at that instant.
  Every model call streams: the loop buffers reasoning and body fragments
  separately, flushes the pending buffer when the kind switches, and coalesces
  each kind at 64 characters or 100 ms into `ASSISTANT_REASONING` or
  `ASSISTANT_DELTA` events (each kind's first fragment goes out at once). A
  call closes with one `ASSISTANT_FINISHED` carrying the authoritative reply --
  empty on failure or cancel -- while `TURN_FINISHED` keeps the turn's `reply`
  (plus an `error` category when a provider error aborted the turn, which also
  emits an `ERROR` event with the full message). A quota, billing or auth
  failure closes the turn, not a terminal front: `coco agent` reports it as a
  notice and keeps the prompt and session open, so a topped-up quota or a fixed
  key can retry; line mode still exits with the failure for scripts.
  The loop always passes `on_delta`, so a third-party `Model` implementation's
  `complete` must accept the keyword.
- `FrontHost` (`coco.agent.front`) is the shared front kernel: startup snapshot,
  command catalogue, event-to-view dispatch, resource intent server and
  `Bridge` handoff. It provides the `ResourceFront` marker on behalf of
  whichever front is attached; `coco.agent.keymap` reads the keymap (defaults
  plus `keymap.yaml` root/`fronts.<id>` overrides), and `coco.agent.statusbar`
  reads the shared `status.yaml` layout.
- `ChatUI` is the resource front: on a tty it runs a Textual app on its own
  thread. `ChatApp.compose` lays out a `VerticalScroll` transcript (`Static`
  blocks), the `#surfaces` static area for the TUI manifest's `bar` / `toast` /
  `inbox` views and the current `overlay` view, a rounded prompt
  row with a `❯` prefix and `TextArea` editor, and a single-line `#status` bar
  (as described in `docs/tui-design.md`). `inspector` views are shown only
  while toggled with `ctrl+o`, not as a permanent dump beside the conversation. The app consumes the runtime's field-only resource
  definitions, list snapshots and watch deltas through
  `FrontKernel(TUI_MANIFEST)`: `coco.agent.tui_presentation` owns every view,
  label, key hint and status-bar order, and the generic
  `list`/`form`/`detail`/`bar`/`inline`/`status`/`inspector`/`inbox` renderers
  consume the local projection. Every action becomes a `ResourceIntent` whose
  structured `IntentReply` re-renders a rejected form in place or presents its
  domain result in the UI. Tool calls, turns, approvals, changes and usage
  come from their session-scoped resources: `coco-tools` contributes neutral
  `ToolDisplay` data that the agent projects into `ToolCall.status` as
  headline, meta, detail, plain-text body, syntax, failure and duration; the
  TUI inline row enters the transcript in resource arrival order, updates in
  place on resource events, and shows only role/headline, meta and detail --
  tool output and diff bodies stay hidden by default; the `ToolCall` inspector
  opened with `ctrl+o` shows the full body in the format its manifest selects;
  the TUI ignores
  `TOOL_STARTED` / `TOOL_FINISHED` for transcript rendering (line mode prints
  them to stderr).
  The status bar consumes only the TUI manifest's local `status` projections,
  ordered by the `status.yaml` layout with extra `core/StatusItem` items
  (`id` / `value` / `active`) appended by the manifest's order map; it has no
  local review/state/model fallbacks and `status` views are not repeated in
  `#surfaces`; `inline` resource views (tool calls, changes, notices) append to
  the transcript flow instead of the pinned surface area. Conversation blocks stay on the bus event channel: user input
  is appended as `❯ text`, reasoning fragments accumulate into one folded
  dim-italic block that shows only `thinking · N chars` until
  `ctrl+t` expands it, body deltas grow one live Markdown block that `ASSISTANT_FINISHED`
  replaces with the authoritative reply, review lines append in warning color,
  and notices append as notice lines. ctrl+c cancels the in-flight turn and
  arms exit; a second press within 1.5 seconds quits. `quit` ships unbound;
  action chords are remapped through `keymap.yaml` root/`fronts.tui`
  overrides, and unknown actions or bad values are reported at startup and
  ignored. Everywhere else it is line mode: stdin lines, no prompt surface,
  approvals refused; body deltas are not printed, and each model call writes
  only its authoritative reply at `ASSISTANT_FINISHED`, so a discarded
  attempt never reaches stdout and each committed call closes its line once,
  and reasoning stays off stdout. A `RETRY` event marks an attempt boundary:
  the TUI drops its live block before the replacement call streams. The driver
  injects it through `run_session`'s `extra` parameter, which registers it
  under the driver's own key and distribution name.
- Runtime controllers project sessions, models, providers, profiles and
  commands as field-only resources; overlay list views open from the TUI
  manifest, and kind-level actions carry their `kind_level` and `input`
  metadata. The TUI renders these overlays generically in its surface area
  (lists/Tables and generated forms); an action with inputs opens a form from
  the action input schema and submits it as a resource intent. The core
  validates and routes each intent; the reply reports structured validation
  errors back into the form and domain results (for example `CommandResult`)
  for the UI to present. Resource action events (`sessions.open`,
  `sessions.new`, `agent.model.selected`, `agent.profile.selected`,
  `agent.command.invoke`, `agent.turn.cancel`) are translated by the shared
  front into the driver's existing input/cancel channel, so the drive stays
  mode-agnostic. Approvals are `Approval` resources: pending ones project a
  `bar` view in the TUI manifest whose `approve`/`deny`/`always` actions
  (`y`/`n`/`a` by default) become intents; `N` opens the `deny` action's
  form so the refusal carries an optional `note`, which the loop appends to
  the `(denied by operator)` tool result as `(denied by operator: <note>)`.
  Line mode provides a refusing internal approval seat.
- Selection is explicit. `coco agent` and `coco chat` inject every installed `Model` adapter
  the profile does not already list, so one session can switch across
  configured providers without restarting the assembly. With nothing
  configured a bare `/model` opens the projected model list overlay.
- A bare `/model` opens the projected model list overlay (the TUI renders the
  `Model` overlay view; line mode reports the usage line): rows are every
  configured model as `provider / model (wire id)` with the active one marked,
  then one `add model · <provider>` row per provider and `add provider…`.
  Choosing a model submits its `select` action, whose controller emits the
  selection event; the front translates it to `/model provider/model` for the
  drive to reload.
- The add-model and add-provider actions open a form view rendered generically
  in the TUI surface area (line mode has no form). For an existing provider it
  asks the model name, wire id and optional `key=value,...` request parameters;
  for a new provider it also asks the provider name, `type`, base URL (optional)
  and secret name (optional). `type` must name a discovered adapter. Saving
  rewrites the configuration layer that defines the provider whole -- the user
  file for a new provider, the project file when the provider lives there --
  keeps the sections it does not own, writes no credential value, emits the
  selection event, and reports the result as a notice; a rejected form comes
  back with the reason and keeps the draft. Values go to `credentials.yaml`
  through `coco secret set <name>`; the form records only the name.
- A model entry in `config.yaml` carries `id`, the optional endpoint overrides
  `url`, `secret`, `headers`, `timeout` and `extra_body`, the request table
  `params`, free-form `meta`, optional `failure_tiers`, and an optional `cache`
  policy (`enabled`, `ttl`, `retention`, `key`; absent or disabled keeps
  request bodies unchanged). A set override
  replaces the provider-level value; an absent one inherits it. `params` is the
  only request-parameter table: adapters forward it under the wire names and
  reject the keys they build themselves (`model`, `messages`, `input`, `tools`,
  `timeout`, `extra_body`, `stream`, plus the cache-managed `cache_control`,
  `prompt_cache_key` and `prompt_cache_retention`). `meta` is free-form metadata, never sent
  to an adapter; `ModelChoice.meta` carries it. `failure_tiers` declares
  automatic faults (`mode`, `after`, `every`, `count`, `status`, `seconds`) for
  fault injection; an empty or absent list injects none. The shipped adapters
  inject the declared tiers through `coco.api.provider.FailureInjector` before
  any SDK call: `rate_limit` and `server_error` raise `ProviderError` with a
  normalized reason and the status override (default 429 / 500), `timeout`
  waits `seconds` then raises `ProviderError`, `empty_reply` returns an empty
  reply and `truncated_stream` a partial reply; an injected failure never
  reaches the network. An unknown entry key
  is a `CatalogueError`, as is a missing `id`.
- `state.yaml`, in the state home (`~/.local/state/coco/` on Unix;
  `COCO_STATE_HOME` overrides it, and an explicit `COCO_CONFIG_HOME` keeps it
  beside the configuration), remembers the last `provider/model` in
  `chat.model`. Startup restores it when the catalogue still resolves it; a
  selection that no longer exists is cleared (a bare `/model` opens the
  overlay in the TUI, or reports the usage line in line mode); an unparseable
  catalogue is reported and the entry is kept. Line mode has no overlay: a bare
  `/model` there prints the usage line, and selection uses
  `/model <provider>/<model>`.
- Input rings are the `history` plugin's (`PromptHistory`, from
  `coco.api.history`): the front consumes `current`/`append` and re-reads on
  every walk, so a session switch the plugin saw on the bus shows its ring
  here; with no history plugin the ring stays process-local.
- Conversations persist through the `sessions` plugin, which ships as its own
  distribution, `coco-sessions` (the application only consumes the `Sessions`
  contract from `coco.api`). Every conversation is one `{id}.jsonl` in the
  store directory plus a `{id}.reasoning.jsonl` reasoning sidecar -- a JSONL
  turn log whose line order is the history: a `begin` line reserves the id at
  `begin()`, each landing appends one line
  (`turn` for the messages a turn added, `compact` for a folded list), and a
  torn line is skipped on read. The persist runs in the turn's `finally`, so
  an interrupted turn still lands what it recorded, and each landed message
  carries its clock as `ts`. The print entry resumes the latest session by
  default; the terminal entry starts fresh unless `--resume` names one
  (`--new` forces fresh for both), `--resume <id-prefix>` loads one by unique id
  prefix, and `/sessions` is the hot switch: with no argument the terminal
  front opens the projected `Session` overlay list (searchable; columns for
  title, updated time, turns and project; row action `open`; kind-level
  `new` action), while line mode prints the numbered list; `/sessions <prefix>`
  loads, replays the transcript and reports `switched to <id>`; `/new` starts a
  fresh conversation mid-chat -- a new id on the store, the transcript cleared,
  the old one already on disk -- and `/sessions new` reaches the driver through
  the `Command` resource or the input line to do the same. A resume is
  announced as `resumed <id> — <title>`. The store reads a
  top-level `sessions` section:

  ```yaml
  sessions:
    location: user   # user | project -- the core's grant under the data home, or .coco/sessions
    keep: 20         # rolling retention of the newest sessions, 0 keeps all
  ```

  A profile without the plugin runs the same chat with no persistence.
- Every turn carries a system prompt assembled through the `system_context`
  extension point (`coco.api.hooks.SystemSpec`): each implementation returns
  one fragment, and the loop joins the non-`None` fragments into
  `ModelSpec.system` -- Anthropic's top-level `system`, a leading message on
  Chat Completions, `instructions` on the Responses API. The shipped
  implementation is the separate `coco-context` distribution (plugin
  `context`): standing instructions and optional configured `instructions`.
  The `coco-instruction` distribution (plugin `instruction`) contributes the
  guidance files -- the `AGENTS.md` / `CLAUDE.md` files found from the working
  directory upward, the operator's own under the config home, and the
  instruction directories' `*.md` -- re-read every turn so an edit lands on
  the next one; a `*.md` whose frontmatter trigger matches a round is injected
  as a one-shot user-role message through the `turn_notes` extension point
  (`coco.api.hooks.TurnNotesSpec`). The `coco-clock` distribution (plugin
  `clock`) delivers the current local time through the same `turn_notes`
  extension point: the reading as ISO 8601 with its weekday rides a call as a
  call-time-only user-role message, and only when it differs from the last one
  delivered to the session, so the system prompt stays byte-identical across
  turns. The prompt is per-call state, never a session message, so nothing
  about it is persisted.
- Automatic compaction lives in the loop. Before every model call (the first
  call of a turn and between tool rounds) the loop estimates the prompt in
  tokens (`coco.api.models.estimate_prompt_tokens`, anchored on reported
  usage and calibrated from content otherwise; a usage anchor counts only
  when the message sits at or past the session's `usage_anchor_from`, so
  usage carried by messages a fold kept never anchors the estimate). When the
  model declares
  `context_window` and the estimate crosses `context_window - reserve` (the
  reserve asked for through `SessionSpec.session_reserve`, 0 when none is),
  it consults `session_context` with trigger `pressure` and that threshold as
  the budget; a returned fold replaces the ledger, excludes the folded
  messages from anchoring the estimate, lands a compact line
  through the `Sessions` store, emits a `NOTICE` event and is what the call
  sends. When a provider call fails with `context_overflow`, the loop consults
  the hook once with trigger `overflow` and retries the call once on the
  folded ledger; a decline, a hook failure, or a second overflow surfaces the
  original provider error unchanged and ends the turn.
- `/compact` folds the conversation through the `session_context` extension
  point (`coco.api.hooks.SessionSpec`, firstresult): the drive offers the
  session's messages plus the current selection's adapter and resolved spec
  with trigger `manual`, and takes the first non-`None` answer as the
  replacement list. The shipped implementation is the separate
  `coco-compaction` distribution (plugin `compaction`): old turns beyond the
  configured `keep_turns` (default 2) are summarized through the session's
  model, automatic triggers are opt-in (`auto: true`, with `reserve_tokens`).
  No implementation reports `no compaction plugin in this profile`; a
  declining one reports `nothing folded`; a fold reports
  `folded N -> M messages`, lands a compact line through the store, and
  replays the folded transcript on the front. After each turn, and once at
  startup, the drive estimates the conversation's prompt tokens
  (`estimate_prompt_tokens`, with the same `usage_anchor_from` rule: the
  store persists the boundary on every landing line and restores it on load)
  against the selection's `meta.context_window`
  and reports once per crossing -- `context ~N% of window — consider
  /compact`; no metadata, no reminder.
- Slash commands: the TUI handles `/quit` locally and opens kind overlays for
  bare `/model`, `/sessions`, `/profile` and `/commands`; a slash line that
  matches a `Command` resource row submits its `invoke(arguments=...)` action
  (runtime commands emit `agent.command.invoke`, which the front host turns
  into the corresponding driver line, while plugin commands run and return a
  notice); any other slash line is sent through the bridge to the driver. The
  drive dispatches `/model <provider>/<model>`, `/reload`, `/new`,
  `/sessions ...`, `/compact`, `/profile ...`, `/quit` and every plugin
  command contributed through the `commands` extension point
  (`coco.api.commands`, base `CommandPlugin`). The bundled `agent-commands`
  plugin supplies `/tools`; a third-party plugin adds commands the same way.
  Line mode has no overlays: `/model` with no argument prints the usage line,
  `/sessions` prints the numbered list, and `/profile` reports the available
  profiles. `/reload` re-reads configuration and the credential cache without
  re-solving the assembly; a selection that still resolves survives, one that
  does not is cleared with a report. Model selection is per conversation: a
  session stores its own `provider/model`, switching sessions restores that
  conversation's selection, and a new conversation inherits the current one.
  The remembered selection in `state.yaml` is the default for conversations
  that do not carry a model.
- `plan-loop` provides no capability: it is a turn scenario over the loop's
  own valves. With `[plan-loop] enabled: true` every human turn starts in
  planning (or in execution when `plan: false`) and one turn runs a fixed
  `PLAN -> EXECUTE -> REVIEW` state machine. The plan phase is read-only
  (`review_tool` refuses non-read-only tools and `command_rule` refuses shell
  commands the static rules did not approve); the first tool-less reply is a
  fenced YAML plan with `goal`, optional `requirements`, ordered `steps`
  (unique ids, `depends_on` naming earlier steps only, `files`, `deliverable`,
  `check`) and optional `acceptance` (`check`, `artifact` plus `max_bytes`);
  when several acceptance entries name the same artifact, the smallest
  `max_bytes` applies regardless of entry order. A
  malformed or oversized plan returns one format correction with the schema; a
  valid one is parsed, its canonical YAML is written with explicit LF to
  `<plan_dir>/<session>.md`, and `approval: auto` sends it into execution in
  the same turn while `approval: manual` commits it and waits for `/execute`.
  Execution's tool-less reply is offered to a bounded review loop
  (`complete_with_policy`, not streamed). Before the call the harness measures
  a work log independently of `review_tools`: every plan deliverable/file/
  artifact and every path the turn wrote gets its existence and byte size from
  Python's `Path.stat()` -- only a regular file counts as present, a directory
  is reported missing, and a failed stat stays unknown -- while the turn's
  read-only tools supply only the content head (a reader whose schema declares
  `force` is asked for the full text, so a file the turn already read comes
  back as text instead of the repeat-read digest line); every step and
  acceptance check runs verbatim through the statically allowed command tool,
  and its exit code is read from the result header before the first
  `stdout:`/`stderr:` section -- an `exit` line printed in stdout never
  counts, and a header without an exit line answers unknown; the model's own
  `run_command` calls are recorded as evidence. The reviewer inspects the actual deliverables with the same
  read-only tools and allowed commands and answers a strict JSON report --
  `verdict`, `requirements`, `steps`, `artifacts`, `checks`, `gaps`. The report
  is cross-checked against the work log: measured sizes and exits are
  authoritative, missing requirement/step/artifact/check entries are
  synthesized from the plan and the measurements (a missing entry is a gap,
  while an id the plan does not have is a broken report), and a pass
  contradicted by a missing/oversize measured artifact, a failing or unrun
  check, or a non-`done` step becomes gaps. A path `Path.stat()` cannot inspect
  is `exists: None`: it is not reported missing, and an acceptance without a
  command check reports it as an unknown required check (a gap). A directory is
  reported missing. A
  step that cannot be completed is
  reported `blocked` and is a gap even when the final answer explains it. A
  gaps verdict spends one `review_rounds` iteration and returns to planning
  while the budget remains, so the next call writes a revised plan covering the
  gaps; once the budget is spent the reply commits with the gaps recorded. A
  failed or over-budget review is fail-open; an unparsable report is too,
  unless the harness measured a failing point -- that measurement alone
  forces gaps and marks the event `unparsed: true`. The tool-call budget
  feeds a refusal back to the reviewer and continues; the model-call budget's
  last call is tool-less and must answer. The review's model calls and token
  usage stay outside the turn snapshot. The reviewer never prompts a human --
  no gate, no tool review and no command-rule hook -- and refuses
  `background: true`. `review_tools: false` gives the reviewer model no tools
  and restores the single tool-less call; the harness still measures and runs
  checks. Every close is
  reviewed with `closing=True`, an empty or unusable capilogue reply included:
  gaps reject the close, the marker lands, and no repair round follows; a
  plan- or pending-phase close is never captured as a plan (the trace records
  `verdict: skipped`). A new human turn resets to planning and clears the plan
  and review budget; a `pending` manual plan survives until `/execute` or a
  new plan capture, an approved manual plan runs the next turn, and a `/plan`
  under `plan: false` keeps planning for the next turn. `/plan` re-enters
  planning, `/plan show` prints the
  canonical YAML, and `/execute` approves a manual plan. The plan file is the
  durable artifact and is UTF-8 with explicit LF; the plugin's own state is per
  session and per process.
  Events: `plan-loop.phase {session, phase, from, to, reason}` on every
  transition; `plan-loop.worklog {session, artifacts, checks, failed}`;
  `plan-loop.review` with `verdict` (`pass|gaps|error|skipped`) plus
  `steps_done/total`, `artifacts_pass/total`, `checks_pass/total` and `gaps`
  on success, `tool_calls`, a non-closing `round`, `closing: true` on a
  close, and `unparsed: true` when measurements forced the verdict despite a
  report that did not parse; `plan-loop.review_call {session, call, calls,
  tools}` lands before
  each reviewer model request, so a supervisor sees the call in flight while
  the non-streaming reply is pending; `plan-loop.check_call {session, id,
  source}` lands before each plan check command, which runs outside the
  loop's tool pipeline; `plan-loop.review_tool` records each
  attempt; `plan-loop.error`
  records a rejected plan (a rejected report records `plan-loop.review` with
  `verdict: error`). Setup refuses an assembly whose selected
  loop cannot fund the phases (`finish_retries` of `2 + 2*review_rounds` with
  auto approval, `1 + 2*review_rounds` with manual, `2`/`1` when review is
  off, and `review_rounds` when `plan: false`), and refuses
  `strict_final_answer` while the plan phase is on. The review call reuses the
  turn's generation parameters; it invents no provider-specific cap key. The
  plan phase is a workflow constraint, not a sandbox: static command allow
  rules and a misdeclared `read_only` tool can still run.

  | field | default | notes |
  |:---|:---|:---|
  | `enabled` | false | register the scenario's hooks and commands |
  | `approval` | `auto` | `auto` continues into execution; `manual` waits for `/execute` |
  | `plan` | true | run the structured plan phase; false starts in execution and disables replanning |
  | `review` | true | run the bounded review loop before an execution reply commits |
  | `review_rounds` | 2 | review iterations a gaps verdict may demand; the last commits with gaps |
  | `review_tools` | true | let the reviewer inspect deliverables with read-only tools and allowed commands |
  | `review_tool_rounds` | 4 | total review model calls; the last is tool-less |
  | `review_tool_calls` | 8 | review tool attempts that may run |
  | `review_tool_chars` | 4000 | clip one review result; 0 disables |
  | `plan_dir` | `.agents/plans` | plan file directory, relative to the working directory |
  | `plan_max_chars` | 16000 | refuse a plan reply longer than this |
  | `instructions` | `""` | deployment text appended to every phase note |
  | `review_retries` | 1 | rate-limit waits for the review call |
  | `review_base_seconds` | 1.0 | first review wait |

- `agent-echo` provides `Model` as `"echo"` -- the reference implementation
  that needs no network. The bundled `echo` profile assembles it for tests and
  development; the add-provider `type` list never offers `echo`. Real providers
  are their own distributions: `coco-provider-openai` (Chat Completions and
  Responses) and `coco-provider-anthropic` (Messages).
- Tools come from the `coco-tools` distribution. The loop aggregates the
  `tools` extension point (`coco.api.tools`, `tools(session, spec)`) fresh
  each round with the turn's session and resolved model, so a
  third-party toolset joins the same way and may specialize on either. `run_command` refuses heredoc-fed
  content before anything else runs (`shell heredoc input is intercepted:
  write the content with write_file, then run the file`) -- content goes into
  a file first; arithmetic shifts and a quoted `<<` are not heredocs. A `cd`,
  `pushd` or `popd` segment is refused the same way (`run_command runs in
  cwd — set it instead of cd`): the directory is declared per call
  through `cwd`, validated against the working tree and the temp
  directory, and every result names where it ran.

`coco agent` opens the terminal front and `coco chat` runs the print front --
one `coco.commands` entry point the core CLI discovers at startup registers
both (and `coco exec`) -- against the same session. `coco chat` reads one turn per line and prints each reply;
`/model <provider>/<model>` selects a configured model in either entry,
`/reload` re-reads configuration and credentials, `/tools` (a plugin command)
lists the toolset the model may call, `/sessions` switches saved sessions, `/compact`
folds the conversation through the `session_context` extension point, `/quit`
leaves. `--resume <id-prefix>` resumes a saved session, `--new` starts fresh,
and the terminal entry starts fresh by default. `coco agent` refuses to start
off a tty and points at `coco chat`. A message sent before any selection reports that no
model is selected and runs no turn. The bundled `agent` profile lists the
tools, loop, session store, compaction, instruction, clock, context,
auto-review, built-in commands, trace, work-guard and the plan scenario; `echo` adds the
echo adapter; the
provider packages bundle profiles of their own (`coco agent -p openai`); the
separate `coco-code-agent` distribution ships a `code` profile that adds its
coding prompt fragment to the same assembly (`coco agent -p code`, or
`coco chat -p code` for print).

`core.profile_paths` in `config.yaml` names further profile directories, each
relative to the config home or absolute (`~` expanded). They are searched
after the user's own `profiles/` directory and before the bundled package, an
earlier entry shadowing a later one; a directory that does not exist is
skipped.

`coco chat` is pipe-clean: each stdin line is one turn, only the assistant's
reply text goes to stdout, and model notices, session reports, tool lines and
errors go to stderr. The conversation continues by default (latest session,
`--new`, `--resume <prefix>`); `--ephemeral` keeps it in memory and touches no
session file, and cannot be combined with `--resume`. `--model
<provider>/<model>` selects the model for that run only and leaves the
remembered selection alone. With `--final-only` stdout carries only the
authoritative per-turn reply, for machine consumption; stderr keeps status,
reasoning and tools.

`coco exec --json [OPTIONS] [PROMPT]` is the headless one-shot entry: one
prompt (the positional argument, or the whole stdin when omitted) -> one turn
-> exit. `--json` is required; stdout is NDJSON only, one event envelope per
line flushed as it arrives (`v`, `seq`, `ts`, `type`, `kind`, `data` with the
event's `detail` unchanged), followed by a final `exec.result` line written
after `turn.finished`. Diagnostics and tool lines stay on stderr. The flags
`--profile`, `--model`, `--new`, `--resume`, `--ephemeral`, `--max-events N`
and `--final-only` mirror `coco chat`; no slash commands are dispatched. There
is no interactive approval gate: an `ask`-policy tool is refused as in line
mode. Exit codes: 0 completed, 2 configuration/selection/setup failure, 75
quota/rate limit, 1 other provider failure, 130 interrupt. The envelope shape,
per-type payloads, schema and result line are in [docs/exec-json.md](../../docs/exec-json.md).

## Runtime hosts and workspace

`coco.agent.runtime` exposes the agent application's runtimes over the
shared `coco.api.front` ports. `LocalRuntimeHost` runs one assembly per
in-process runtime thread; `ProcessRuntimeHost` starts
`python -m coco.agent.runtime.daemon` and multiplexes runtimes over
newline-delimited JSON stdio frames. Both attach a `RuntimeFrontHost` to the
drive and forward the same semantic `RuntimeView` calls. Project lists are
front-owned.
Session records carry optional `project`, `cwd` and
`model` metadata so a project-scoped front can group conversations without
guessing and each conversation keeps its selected model across switches.
