# coco-api

The coco contract surface: the only `coco` module a plugin may import.

It holds the shared data models, the `Plugin` base class, the `Context`
protocol, the extension-point markers, and the error types. It depends on no
other coco layer, which is what makes the layering rule a property of the
install graph rather than a convention.

It defines no capability protocol and no hook. A layer that needs an interface
declares it: any `typing.Protocol` is a capability, selected by its class name
under `[select]`; any class of `@hookspec` methods is an extension point,
registered with `ctx.register_hookspecs`.

Third-party plugins declare a dependency on this distribution:

```toml
dependencies = ["coco-api>=0.1,<1"]
```
