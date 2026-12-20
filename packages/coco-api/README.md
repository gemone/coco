# coco-api

The coco contract surface: the only `coco` module a plugin may import.

It holds the shared data models, the `Plugin` base class, the `Context`
protocol, the extension-point markers, and the error types. It depends on no
other coco layer, which is what makes the layering rule a property of the
install graph rather than a convention.

It defines the capability protocols plugins adapt to (`Model`, `Tool`,
`Command`) and their hookspecs (`ToolsSpec.tools(session, spec)`,
`ToolGuidanceSpec.tool_guidance(session, spec)`, `CommandsSpec`). Any other
`typing.Protocol` a layer declares is a capability too, selected by its class
name under `select`; any class of `@hookspec` methods is an extension point,
registered with `ctx.register_hookspecs`. A hook implementation declares only
the parameters it uses -- pluggy hands each one its declared arguments -- so a
zero-argument implementation against a hookspec that also names the session
and the resolved model keeps working unchanged.

The display contracts are data, not widgets. `UiRole`, `UiTone`, the content
nodes `UiText` / `UiCode` / `UiDiff` / `UiImage` and `UiCapabilities` define
front-neutral UI metadata; fronts negotiate nodes against their capabilities
and degrade unsupported nodes to plain fallbacks. `ToolView` describes one tool
call for a front's rail (with optional structured `content`) and
`UiSpec.tool_view` contributes such views -- first non-`None` wins, `None`
declines, no implementations leaves the front its generic rail. `PanelView`, the `Panel` protocol and `PanelSpec.panels` do the
same for front panels: a panel carries a `name`, `open` renders the first
view -- `options`, `form`, `bar` or `info` -- and `submit` answers a
selection or a form through the host facade (`send` posts a driver line,
`answer` adjudicates a pending approval), returning a report, a re-render,
or nothing; the front reads the registry per request, so setup order is
free, and two panels under one name resolve to the first delivered.
`UiPlugin` and `PanelPlugin` are bases whose `setup` declares the spec,
then registers their implementations. Views and panels are display-only: the
host renders, `None` declines, and a display failure fails open -- the
result text stays what the model reads and the ledger keeps. The front-side
protocols `Gate`, `Console` and `PanelFront` live here too, so terminal, GUI
and line fronts implement the same contract; `Console.interactive`
distinguishes live sessions from line mode.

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

## Declaring configuration

A plugin declares its configuration as a struct. The struct is the definition:
field names are the section's keys, the annotations are the types and
constraints, the defaults are the effective values, and the struct's docstring
is the description `coco explain <plugin>` prints beside the current values.

```python
class MyConfig(Section, frozen=True):
    """The plugin's section, described for ``coco explain``."""

    retries: Annotated[int, msgspec.Meta(ge=1)] = 3


class MyPlugin(Plugin):
    config_spec = MyConfig
```

The plugin reads its section through the spec, and only through the spec --
`ctx.config(MyConfig).retries`. The section was converted at plan time, so the
handed-back instance is frozen, defaults applied, constraints enforced, and
unknown keys refused. For a plugin that declares no `config_spec`, the raw
`ctx.config()` call still returns the verbatim `[<plugin>]` table; a declared
plugin's raw call is a `ContractViolation` -- one door per plugin keeps a
declared section from being read past its declared types. Naming a struct the
plugin did not declare is refused too, and a broken declaration -- a
`config_spec` that is not a struct subclass -- is a plan-time
`ContractViolation` naming the plugin: the plugin's declaration is broken, and
no operator configuration can fix it.

Fields follow the registration spec. Every field states four things: the key
(the field name), the type and constraints (the annotation), the default (the
effective value -- there are no "absent means something else" fields), and the
description (prose in the struct docstring). The kinds a field may take:

- **bool** exact: `enabled: bool = False`; a bool never stands in for a number.
- **int and float** with `Annotated[int, msgspec.Meta(ge=1)]` value bounds; a
  numeric string converts (`"3"` → `3`), a bool does not.
- **enum**: `Literal["project", "machine"]`.
- **text**: `profile: str = "default"`.
- **path**: a string, `~` expanded, its relative base stated in the field
  prose, empty meaning the default location.
- **credential name**: the `credentials.yaml` name, read through `ctx.secret`;
  the secret itself never sits in config.
- **lists and free mappings**.
- **nested `Section`**: `journal: JournalConfig = JournalConfig()`.

A field never reads an environment variable (the shipped legacy exceptions say
so in their field prose), and unknown keys are refused: a typo in a section is
a configuration error naming the field.

## Binding to profiles

A plugin names the profiles it is meant for with `exclusive_profiles` on the
class, beside `provides`:

```python
class MyPlugin(Plugin):
    exclusive_profiles = ("code",)
```

Empty -- the default -- installs the plugin wherever a profile lists it. A
non-empty tuple binds it to those names: an assembly from any other profile
that lists it fails at planning, naming the plugin and both profile names --
`plugin 'x' is exclusive to profile 'code'; profile 'agent' cannot install it`
(the plural `profiles` when the tuple names several). The binding is read off
the class like every other declaration, so it is checked before any setup
runs; a declaration that is not a tuple of profile names is the plugin's own
broken declaration, a plan-time `ContractViolation` no operator configuration
can fix.

## Declaring storage

A plugin that keeps local files declares its slots on the class, beside
`config_spec`, and the core grants the directory:

```python
class MyPlugin(Plugin):
    stores = (StoreSlot("sessions"), StoreSlot("attachments", "data"))
```

`name` is the directory name under the plugin's namespace -- one bare
directory name: empty, `.`, `..`, or anything carrying a separator is refused
when the slot is built -- the core grants
`<state or data home>/<plugin key>/<name>/`, the slot's `kind` picks the home,
and the core creates the directory. Declaring a slot is asking the core for
storage -- a plugin that declares nothing gets none, and `ctx.store` for an
undeclared name is a `ContractViolation` (the core stores nothing a plugin did
not register). A plugin relocates a granted slot only through a path field it
declares in its own section.

Third-party plugins declare a dependency on this distribution:

```toml
dependencies = ["coco-api>=0.1,<1"]
```

## Assembly and runtime contracts

`coco.api.assembly` defines `ProjectRef`, `PluginSource` (a plugin class plus
optional factory and distribution metadata) and `AssemblyRequest` (profile,
project root, optional pre-merged `AppConfig`, plugin sources, extra plugins,
external profile files and runtime id).  The core resolves profile-driven
assemblies and host-supplied sources through the same validation and lifecycle.

`coco.api.front` defines `RuntimeRef`, `FrontEvent`, `ApprovalRequest`,
`PanelRequest`, `FrontSnapshot`, `RuntimePort` and `RuntimeHost`: a front may
attach one runtime (TUI) or several (desktop cockpit), and each runtime keeps
its own approval, panel, model and task state.  `Console`, `Gate` and
`PanelFront` remain the per-runtime adapter protocols.  `coco.api.tasks` defines
`TaskInfo`, `BackgroundTasks` and the namespaced task event kinds used by the
Tasks pane and attention inbox; `SessionInfo` and `Session` carry optional
`project`, `cwd` and `model` metadata for multi-project hosts and per-conversation
model selection while old records default to empty values.
