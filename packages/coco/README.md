# coco

A coding agent framework named coco.

This distribution carries the core — configuration, discovery, profiles,
resolution, ownership accounting, and the event bus — plus the runtime host, an
inspection CLI, and the bundled profiles.

It ships no plugins. The core hosts an event loop and defines the interfaces; an
agent loop, a model provider, tools, and a UI are plugins, installed as separate
distributions. They register through the same `coco.plugins` entry point group as
a third-party one, so there is no code path only built-ins would traverse.

The runtime can switch a live assembly to another profile without restarting
the process: a driver calls `await ctx.switch_profile(name)` (or a host uses
`Assembler.switch_plan` directly). Plugins shared by both profiles keep their
instance and state, removed plugins are torn down, added ones are set up in the
new resolved order, and planning or setup failures leave or restore the
previous profile. `run_session(..., switch_profiles=False)` leaves the switcher
unbound so a caller that restarts the process (the terminal CLI) keeps its own
restart path.
