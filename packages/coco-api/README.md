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

The display vocabulary is data, not widgets. `UiRole`, `UiTone`, `NodeFormat`,
the content nodes `UiText` / `UiCode` / `UiDiff` / `UiImage` and
`UiCapabilities` define
front-neutral UI metadata; fronts negotiate nodes against their capabilities
and degrade unsupported nodes to plain fallbacks (`adapt_nodes`,
`node_fallback`, `node_kind`). The module holds only this shared vocabulary and
capability negotiation -- the retired presentation contracts (`ToolView`,
`UiSpec`, `PanelView`, `PanelSpec`, `PanelHost`, `PanelFront`, `Gate`,
`Console` and the old panel request) no longer exist here.

Functional surfaces are declared as resources. `coco.api.resources` defines
the resource contract: `ResourceDefinition` (plugin owner, local kind, scope
and retention, normalized `SchemaSpec` / `FieldSpec`, `ViewSpec`,
`ActionSpec`, immutable paths, concurrency, distribution version and
`schema_hash`), `Resource`, `ResourceIntent`, `ViewRef`, `IntentReply`,
`ResourceEvent`, `ResourceController`, `ReconcileApi`, `ResourceWatch`,
`ResourceApi`, the deterministic projection `project(definition, resources,
capabilities, context)` with `ProjectionContext` / `ProjectedView`, and the
resource errors (`ResourceNotFound`, `ResourceConflict`,
`ResourceValidationError`, `ActionRejected`, `MigrationError`). Resource
definitions are YAML files shipped in a plugin package; the core loads and
validates them at discovery/planning time, stamps instances with
`schema_version` / `schema_hash`, and serves them through the resource
runtime.

Views are data and rendering stays a frontend primitive. A front receives the
runtime's resource definitions, lists and watches resources, projects views
through `project()`, and sends `ResourceIntent` values back; display is never
authoritative -- the stored resource and the original result text remain the
truth. Business resources are defined by their owning plugins with Python
controllers; the core runtime only provides storage, validation, watch,
reconcile, action dispatch and migration scheduling, and carries no functional
panel, tool view or UI rendering code.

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

## Declaring resources

A plugin that exposes state as resources declares its YAML definition files
and optional migration directory on the class, then registers one controller
per declared kind during setup:

```python
class MyPlugin(Plugin):
    resource_files = ("resources/*.yaml",)   # relative to the plugin package
    migration_dir = "migrations"             # default "migrations"; None or "" disables

    async def setup(self, ctx: Context) -> None:
        ctx.register_resource_controller("Bookmark", BookmarkController(self))
```

Definitions are validated at discovery/planning time: unknown keys, illegal
scope/retention pairs, unknown binding fields, bad actions or immutable paths,
malformed migration directories, bad YAML migrations and duplicate fully
qualified types fail the plan with a `ContractViolation`. The plugin version
is taken from the entry point's distribution metadata (`dist.version`). The
core registers built-in `core/Notice` and `core/StatusItem` definitions and
controllers; everything else belongs to its plugin. At runtime `ctx.resources`
(and `ResourceApi`) exposes definitions, list-watch, `apply`,
`request_resource_reconcile`, session activation/leaving and namespace purge;
controllers write status through `ReconcileApi` and may apply intents for
other resources. `EventKind` adds `RESOURCE_ADDED`, `RESOURCE_MODIFIED` and
`RESOURCE_DELETED` for bus-ledger consumers.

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

`coco.api.front` defines the public boundary between fronts and runtimes:
`RuntimeRef`, `FrontEvent`, `ApprovalRequest`, `FrontSnapshot` (carrying the
runtime's resource `definitions`), `RuntimePort`, `RuntimeHost`, `FrontPort`,
and the resource-channel frames `DefinitionFrame`, `ResourceSnapshotFrame`,
`ResourceEventFrame`, `IntentFrame`, `IntentReplyFrame` and `ViewRefFrame`. A
front may attach one runtime (TUI) or several (the Flet workbench); each
runtime keeps its own resource list-watch channel, approval, model and task
state. `RuntimePort` exposes the resource channel through `resources`,
`resource_definitions()`, `list_resources()`, `watch_resources()` and
`apply_resource_intent()`. The old runtime-side adapters (`Console`, `Gate`,
`PanelFront`, `PanelRequest`) are removed; interactive fronts are resource
consumers and provide the `ResourceFront` marker capability declared by the
`coco-agent` application, while line mode and headless assemblies use the
internal `ApprovalSeat` / `DriverChannel` seams there.

`coco.api.tasks` defines `TaskInfo`, `BackgroundTasks` and the namespaced task
event kinds; the `Task` resource projects background jobs and the front inbox
aggregates resources that declare an `inbox` surface view. `SessionInfo` and
`Session` carry optional `project`, `cwd` and `model` metadata for
multi-project hosts and per-conversation model selection while old records
default to empty values.
