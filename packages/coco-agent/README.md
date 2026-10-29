# coco-agent

The agent application over the coco core: a simple loop and a chat CLI, wired
in as extensions.

- The provider facade (`Model`) is a contract, not an application artifact: it
  lives in `coco.api` (`coco.api.provider`), so a provider package depends
  only on coco-api -- never on this application.
- `agent-echo` provides `Model` as `"echo"` -- the reference implementation
  that replies with the user's line, so the whole loop runs with zero external
  dependencies. Real providers arrive as their own packages implementing
  `Model` under other names; the profile's `[select]` switches between them,
  and `ctx.select(Model, "name")` reaches a non-default one directly.
- `agent-loop` provides this application's own `Loop` protocol as `"simple"`
  and requires `Model`. One turn: push a trace, emit `TURN_STARTED`, call the
  model, append the reply, emit `TURN_FINISHED`. It does no I/O.
- `coco chat` reads lines from stdin and drives one turn per line. It is a
  `coco.commands` entry point: the core CLI discovers and attaches it at
  startup, and the core neither knows nor imports this distribution.

The bundled `agent` profile lists the two plugins; the core's registry finds
it through the `coco.profile_packages` entry-point group, the same way plugin
entry points are discovered.
