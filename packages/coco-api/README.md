# coco-api

The coco contract surface: the only `coco` module a plugin may import.

It holds the shared data models, the `Plugin` base class, the `Context`
protocol, the extension-point markers, and the error types. It depends on no
other coco layer, which is what makes the layering rule a property of the
install graph rather than a convention.

It defines the capability protocols plugins adapt to (`Model`, `Tool`,
`Command`) and their hookspecs (`ToolsSpec`, `CommandsSpec`). Any other
`typing.Protocol` a layer declares is a capability too, selected by its class
name under `select`; any class of `@hookspec` methods is an extension point,
registered with `ctx.register_hookspecs`.

The display contracts are data, not widgets. `ToolView` describes one tool
call for a front's rail and `UiSpec.tool_view` contributes such views -- first
non-`None` wins, `None` declines, no implementations leaves the front its
generic rail. `PanelView`, the `Panel` protocol and `PanelSpec.panels` do the
same for front panels: a panel carries a `name`, `open` renders the first
view -- `options`, `form`, `bar` or `info` -- and `submit` answers a
selection or a form through the host facade (`send` posts a driver line,
`answer` adjudicates a pending approval), returning a report, a re-render,
or nothing; the front reads the registry per request, so setup order is
free, and two panels under one name resolve to the first delivered.
`UiPlugin` and `PanelPlugin` are bases whose `setup` declares the spec,
then registers their implementations. Views and panels are display-only: the
host renders, `None` declines, and a display failure fails open -- the
result text stays what the model reads and the ledger keeps.

`Model` is one wire interface: `complete(messages, *, spec, tools=None,
on_delta=None)` returns one authoritative `Message`. `on_delta` opts into
streaming -- the adapter calls the sink once per non-empty `Delta`, in the
order the model produced them, synchronously on the caller's task. `Delta`
carries a `DeltaKind`: `TEXT` is the reply body, `REASONING` the model's
display-only thinking, which never enters the authoritative message. The
returned message stays authoritative either way. Without a sink the request is
non-streaming. The keyword is a breaking change for existing implementations:
every `Model` must accept `on_delta` in `complete`; the in-tree adapters are
updated. `Delta`, `DeltaKind` and `DeltaSink` are exported from `coco.api`.

Third-party plugins declare a dependency on this distribution:

```toml
dependencies = ["coco-api>=0.1,<1"]
```
