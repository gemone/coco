# coco-api

The coco contract surface: the only `coco` module a plugin may import.

It holds the shared data models, the `Plugin` base class, the `Context`
protocol, the extension-point markers, and the error types. It depends on no
other coco layer, which is what makes the layering rule a property of the
install graph rather than a convention.

It defines the capability protocols plugins adapt to (`Model`, `Tool`,
`Command`) and their hookspecs (`ToolsSpec`, `CommandsSpec`). Any other
`typing.Protocol` a layer declares is a capability too, selected by its class
name under `[select]`; any class of `@hookspec` methods is an extension point,
registered with `ctx.register_hookspecs`.

Third-party plugins declare a dependency on this distribution:

```toml
dependencies = ["coco-api>=0.1,<1"]
```
