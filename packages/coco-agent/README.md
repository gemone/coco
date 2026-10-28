# coco-agent

The agent application over the coco core: a simple loop, the provider facade
and a chat CLI, each wired in as an extension.

- `coco.agent.capabilities` defines the two protocols upper layers own:
  `Model` (the provider facade: every backend, one shape) and `Loop` (one
  turn). The core defines no capabilities.
- `agent-echo` provides `Model` as `"echo"` -- a reference implementation that
  replies with the user's line, so the whole loop runs with zero external
  dependencies. Real providers arrive as further plugins providing `Model`
  under other names; the profile's `[select]` switches between them.
- `agent-loop` provides `Loop` as `"simple"` and requires `Model`. One turn:
  push a trace, emit `TURN_STARTED`, call the model, append the reply, emit
  `TURN_FINISHED`. It does no I/O.
- `coco-agent chat` reads lines from stdin and drives one turn per line. The
  core's `coco` command stays mechanism-only; this script is the application
  surface.

The bundled `agent` profile lists the two plugins; the core's registry finds
it through the `coco.profile_packages` entry-point group, the same way plugin
entry points are discovered.
