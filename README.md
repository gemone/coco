# coco

A coding agent framework: a **core** plus plugins.

The core does one job: host an event loop and define the interfaces plugins
build on. It contains no agent behaviour — no agent loop, no model provider, no
tools, no UI. Those arrive as separately installed plugins.

The criterion, used everywhere:

> If a thing needs a mechanism to exist before a plugin can do it, that mechanism
> is core. Otherwise it is a plugin.

## Current state

The core is complete; the tree ships no plugins. An empty assembly is the normal
case, and it is a success:

```
$ coco doctor
default: ok (0 plugins)

$ coco explain -p default
profile: default
order: 0 plugin(s)
selected:
  (none)
```

`coco run` assembles the profile, hosts the event bus until it settles, and tears
down whatever the plugins registered.

| | |
|:---|:---|
| core | configuration, discovery, profiles, resolution, context, event bus |
| runtime | assembly sequence, rollback, shutdown, event-loop host |
| plugins | none — a plugin is any distribution registering in `coco.plugins` |
| cli | `ls` / `explain` / `doctor` / `run` |

`coco ls`, `explain` and `doctor` answer "what would run" without running any
plugin's `setup`. Discovery does import plugin modules to read their
declarations.

## Layout

```
packages/
  coco-api/     the contract surface; its own distribution, and the only coco
                module a plugin may import
  coco/         core, runtime, the CLI, the bundled profiles
```

The two share the `coco/` namespace as PEP 420 implicit namespace packages, so
`coco-api` can be installed and released independently of the application.

## Try it

```bash
uv sync
uv run coco ls                          # what was discovered
uv run coco doctor                      # solve every profile, run none
uv run coco explain -p default          # what would be assembled, and in what order
uv run coco run -p default              # assemble, host the bus, shut down
```

The bundled `default` profile lists no plugins. That is the point: it is how the
claim "the core holds no business capability of its own" stays checkable.

## Gates

```bash
uv run pytest                            # tests
uv run ruff check packages tests         # style
uv run pyright                           # types
uv run lint-imports                      # layering contracts
```

## Docs

- [docs/architecture.md](docs/architecture.md) — the core, with a flow diagram
- [packages/coco-api/README.md](packages/coco-api/README.md) — what a plugin may
  import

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
