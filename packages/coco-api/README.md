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

`Model` is one wire interface: `complete(messages, *, spec, tools=None,
on_delta=None)` returns one authoritative `Message`. `on_delta` opts into
streaming -- the adapter calls the sink once per non-empty fragment of the
reply body, synchronously on the caller's task, and the returned message stays
authoritative. Without a sink the request is non-streaming. The keyword is a
breaking change for existing implementations: every `Model` must accept
`on_delta` in `complete`; the in-tree adapters are updated. `DeltaSink` is
exported from `coco.api`.

Third-party plugins declare a dependency on this distribution:

```toml
dependencies = ["coco-api>=0.1,<1"]
```
