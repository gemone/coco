Title: coco 资源层设计（资源定义与通用前端）
Author(s): gemo
Last updated: 2026-12-21
Status: 已实现

本文描述已实现的资源层：资源定义以插件包内的 YAML 自定义内容声明，资源类型由插件键限定，版本取自发行版 `pyproject.toml` 版本，核心提供存储、校验、watch、调谐、动作分发与迁移调度，TUI 与 GUI 作为外部消费者用通用原语渲染。实现以代码为准，本文与当前实现同步。

## 定位与判据

核心只承载资源机制与契约（定义加载与静态校验、存储、watch、调谐、动作分发与迁移调度）；业务资源 kind 由所属插件以 YAML 声明定义、以 Python 实现控制器，资源状态由控制器经 reconcile / status / 动作维护；TUI 与 GUI 是资源消费者，只消费定义、list-watch 数据与视图投影，只回发意图消息。插件面可见状态此前由各插件逐功能提供的视图契约（`PanelView` / `PanelSpec`、`ToolView` / `UiSpec`、状态段与面板）已经退场，资源层把这些状态收束为声明式资源；TUI 与 GUI 不注册资源定义、迁移目录或控制器。核心内置通用呈现 kind（`core/Notice`、`core/StatusItem`），供插件与控制器经资源 API 发布。

判据沿用核心判据：

1. 资源存储、校验、watch、调谐队列、动作分发与迁移调度是插件做资源前必须存在的机制，归核心。核心不认识业务名词。
2. 业务资源定义由所属插件以 YAML 声明；通用呈现类 kind 由核心资源运行时内置。
3. 视图是数据，渲染是前端原语。显示层永不权威：模型读到、账本保存、导出携带的内容始终来自原路径。

## 流程图

```mermaid
flowchart LR
    front[TUI / GUI 外部消费者] -->|list / watch| api
    front -->|ResourceIntent| api
    pkg[插件包<br/>YAML 定义 + 迁移目录 + 控制器] -->|发现与规划期加载| api

    subgraph core [核心资源运行时]
        direction TB
        api[契约校验<br/>类型 / 动作 / schema / 版本] --> store[资源存储<br/>内存 + SQLite WAL<br/>resourceVersion / generation]
        store --> watch[watch 增量 + 总线事件]
        store --> queue[调谐工作队列<br/>按资源键合并]
        queue --> ctrl[controller.reconcile]
        ctrl -->|status 写入| store
        queue --> action[动作分发<br/>controller.on_action]
        mig[升级与迁移<br/>schema_hash 判定 / YAML + SQL 迁移] --> store
    end

    watch -->|ResourceEvent / 投影视图| front
    pkg --> ctrl
```

## 概念

| 概念 | 含义 |
|:---|:---|
| 资源定义（ResourceDefinition） | YAML 声明经核心规范化后的类型定义：所有者插件键、本地 kind、作用域、保留级别、spec / status schema、视图、动作、不可变字段、并发度、发行版版本与 schema 哈希 |
| 资源类型 | 全称 `<plugin-key>/<Kind>`；插件键限定归属，版本不进入类型身份 |
| 资源实例（Resource） | 一个对象：`kind`（全称）、metadata、spec（期望状态）、status（观测状态） |
| 资源意图（ResourceIntent） | 唯一写路径：create / update / patch / delete / action；经核心校验后路由 |
| 资源事件（ResourceEvent） | 已提交变更的广播：总线事件留痕，watch 流送实例数据 |
| 资源控制器（ResourceController） | 每种 kind 一个：`reconcile`、`on_action`、`on_deleted`、可选 `migrate` |
| schema 哈希（schema_hash） | 当前 spec / status schema 规范化内容的 SHA-256；用于判定旧实例是否需要迁移 |
| 迁移（migration） | 插件包迁移目录中的 YAML 声明式改写与 SQL 语句，按目标版本顺序作用于旧实例 |

作用域决定命名空间：

| 作用域 scope | 命名空间 namespace |
|:---|:---|
| `session` | 会话 id |
| `assembly` | runtime id |
| `user` | 空串 |

metadata 带 `uid`（创建时生成且稳定）、`resource_version`（全局单调递增，每次变更推进）、`generation`（只在 spec 变化时推进）、`labels`、`annotations`、`created_at`、`namespace` 与 `name`；核心另盖章只读字段 `schema_version`（插件发行版版本）与 `schema_hash`（写入时的 schema 哈希）。

## 契约层：`coco.api.resources`

### 规范化定义

```python
@dataclass(frozen=True, slots=True)
class ResourceDefinition:
    owner: str                                # 插件键
    kind: str                                 # 本地 kind
    scope: Literal["session", "assembly", "user"]
    retention: Literal["ephemeral", "session", "durable"]
    schema: SchemaSpec                        # spec / status 字段定义
    views: tuple[ViewSpec, ...]
    actions: tuple[ActionSpec, ...]
    immutable: frozenset[str]                 # spec 中不可修改的字段路径
    concurrency: int = 1                      # 该 kind 的调谐并发度
    version: str = ""                         # 核心注入：发行版版本
    schema_hash: str = ""                     # 核心计算：spec / status schema 哈希

    @property
    def type(self) -> str:
        return f"{self.owner}/{self.kind}"
```

- 定义源文件是插件包内的 YAML；核心在发现与规划期读取并规范化，未知键拒绝。`Plugin.resource_files` 是相对插件包目录的 glob 元组（默认空），`Plugin.migration_dir` 是相对路径（默认 `migrations`，`None` 或空串关闭）。
- 插件版本取自定义该插件入口点的安装分发元数据（`entry_point.dist.version`），与 `pyproject.toml` 的 `[project].version` 一致；核心内置 kind 取核心发行版版本（不可得时 `0.0.0`）。
- 规划期校验重复全称类型（含与核心内置 kind 冲突）、schema 字段定义、作用域与保留级别组合、视图绑定路径是否存在于 spec / status schema、动作重名、动作输入 schema、静态参数合法性、不可变字段存在性、迁移目录结构与 YAML 迁移内容；校验在 `resolve.solve` 末步完成，结果作为 `Plan.resources` 传入运行时。
- 定义与控制器一一对应，所有权记在注册者的插件键或运行时应用键下。`Notice`、`StatusItem` 属于通用呈现，由核心资源运行时以所有者 `core` 内置（全称类型 `core/Notice`、`core/StatusItem`）。

`schema` 规范为 `SchemaSpec(spec=..., status=...)`，字段是 `FieldSpec` 元组（含类型、必填、可空、默认值、约束、`of` 与嵌套 `fields`）；视图是 `ViewSpec(name, surface, component, config)`，`config` 是冻结且 wire 安全的映射；动作是 `ActionSpec(name, label, tone, key, kind_level, args, input)`；条件为 `Condition(path, equals)`。缺省 `schema_hash` 时由 `SchemaSpec.hash` 计算；视图、动作标签与说明文字不进入哈希，字段名、类型、必填、可空、默认值、约束与嵌套定义进入哈希。

### 插件包与 YAML 定义

```toml
# packages/coco-bookmarks/pyproject.toml
[project]
name = "coco-bookmarks"
version = "0.4.0"

[project.entry-points."coco.plugins"]
bookmarks = "coco.bookmarks:BookmarkPlugin"
```

```python
class BookmarkPlugin(Plugin):
    resource_files = ("resources/*.yaml",)   # 相对插件包目录，发现与规划期加载
    migration_dir = "migrations"             # 相对插件包目录，默认 migrations；None 或空串关闭

    async def setup(self, ctx: Context) -> None:
        ctx.register_resource_controller("Bookmark", BookmarkController(self, ctx))
```

```yaml
# resources/bookmark.yaml
kind: Bookmark
scope: user
retention: durable
spec:
  url: {type: text, required: true}
  title: {type: text, default: ""}
  tags: {type: list, of: text, default: []}
status:
  checked_at: {type: timestamp, nullable: true}
views:
  list:
    surface: overlay
    component: list
    title: bookmarks
    columns:
      - {label: title, bind: "{spec.title}"}
      - {label: url, bind: "{spec.url}"}
    search: true
    row_action: open
    kind_actions: [add]
    empty: no bookmarks
  add:
    surface: overlay
    component: form
    title: add bookmark
    fields:
      - {name: url, label: url, required: true}
      - {name: title, label: title, placeholder: optional}
    submit_action: add
  detail:
    surface: inspector
    component: detail
    title: bookmark
    sections:
      - fields:
          - {label: url, bind: "{spec.url}"}
          - {label: checked, bind: "{status.checked_at}", format: timestamp}
actions:
  add:
    label: add
    kind_level: true
    key: a
    input:
      url: {type: text, required: true}
      title: {type: text, default: ""}
  open: {label: open}
  remove: {label: remove, tone: error}
```

schema 字段词汇保持闭集，与配置字段规约同源：

| 类型 | 含义 |
|:---|:---|
| `text` | 字符串；可带 `min_length`、`max_length`、`pattern` |
| `int` / `float` | 数值；可带 `min`、`max` |
| `bool` | 布尔值，严格类型 |
| `enum` | 枚举，配 `values` 列表 |
| `timestamp` | 时间戳 |
| `path` | 路径文本，`~` 展开 |
| `secret` | 凭据名或掩码文本；表单按密钥处理 |
| `list` | 列表，配 `of` 子类型 |
| `mapping` | 自由映射 |
| `section` | 嵌套对象，配 `fields` |
| `nodes` | `UiNode` 元组（文本、Markdown、代码、diff、图片） |

字段修饰符：`required`、`nullable`、`default`、值域与长度约束。默认值即生效值；未知字段拒绝；动作 `input` 使用同一字段词汇。动作参数由静态 `args` 与表单输入合并后按 schema 校验。

### 实例、意图与回执

```python
@dataclass(frozen=True, slots=True)
class Resource:
    kind: str                                  # "<plugin-key>/<Kind>"
    metadata: ObjectMeta
    spec: Mapping[str, Any]
    status: Mapping[str, Any]

@dataclass(frozen=True, slots=True)
class ResourceIntent:
    op: Literal["create", "update", "patch", "delete", "action"]
    kind: str                                  # "<plugin-key>/<Kind>"
    namespace: str = ""
    name: str = ""
    spec: Mapping[str, Any] | None = None
    action: str = ""
    args: Mapping[str, Any] = field(default_factory=dict)
    resource_version: int | None = None
    request_id: str = ""

@dataclass(frozen=True, slots=True)
class ViewRef:
    kind: str                                  # "<plugin-key>/<Kind>"
    view: str
    namespace: str = ""
    name: str = ""
    payload: Mapping[str, Any] = field(default_factory=dict)

@dataclass(frozen=True, slots=True)
class IntentReply:
    request_id: str
    ok: bool
    error: str = ""
    notice: str = ""
    view: ViewRef | None = None

@dataclass(frozen=True, slots=True)
class ResourceEvent:
    op: Literal["added", "modified", "deleted"]
    resource: Resource
    resource_version: int
```

- 前端与插件只经 `ResourceIntent` 写资源。`update` / `patch` / `delete` 携带 `resource_version` 做乐观并发；未携带时按当前版本处理。`update` 要求完整 spec，`patch` 是 spec 顶层字段替换，合并后按完整 schema 校验；未知字段、类型错误、不可变字段修改都在核心被拒。spec 规范化后与旧值相同的写入幂等成功，不推进版本、不广播。
- `status` 不从意图写入，由控制器经 `ReconcileApi` 写入。核心校验 status schema；status 写入不推进 generation，不入队调谐；status 相同时不写不广播。
- 意图被拒时回 `IntentReply(ok=False, error=...)`，错误文本给字段路径、未知动作或版本冲突，资源保持不变。动作成功可回 `notice` 文本或 `ViewRef`（下一步表单、新列表、详情）。
- 总线事件词汇为 `RESOURCE_ADDED`（`resource.added`）/ `RESOURCE_MODIFIED`（`resource.modified`）/ `RESOURCE_DELETED`（`resource.deleted`），detail 为 `{kind, namespace, name, resource_version}`，供 journal、trace 与插件订阅留痕；事件不携带资源全文，watch 流单独送实例。

### 控制器与写接口

```python
class ResourceController(Protocol):
    async def reconcile(self, resource: Resource, api: ReconcileApi) -> None: ...

    async def on_action(
        self,
        resource: Resource | None,
        action: str,
        args: Mapping[str, Any],
        api: ReconcileApi,
    ) -> str | ViewRef | None: ...

    async def on_deleted(self, resource: Resource) -> None: ...

class ReconcileApi(Protocol):
    @property
    def resource(self) -> Resource: ...

    async def status(self, status: Mapping[str, Any]) -> Resource: ...
    async def apply(self, intent: ResourceIntent) -> IntentReply: ...
```

`ResourceApi` 是运行时对插件、驱动与前端统一暴露的资源接口：

```python
class ResourceApi(Protocol):
    def definitions(self) -> tuple[ResourceDefinition, ...]: ...
    def definition(self, kind: str) -> ResourceDefinition | None: ...
    def get(self, kind: str, namespace: str, name: str) -> Resource | None: ...
    def list(
        self, kind: str | None = None, namespace: str = "", since: int | None = None
    ) -> tuple[tuple[Resource, ...], int]: ...
    def watch(
        self,
        handler: Callable[[ResourceEvent], None],
        *,
        since: int = 0,
        kind: str | None = None,
        namespace: str = "",
    ) -> ResourceWatch: ...
    async def apply(self, intent: ResourceIntent) -> IntentReply: ...
    def request_reconcile(
        self, kind: str, namespace: str = "", name: str = ""
    ) -> None: ...
    async def activate_session(self, namespace: str) -> None: ...
    async def leave_session(self, namespace: str) -> None: ...
    async def purge_namespace(self, namespace: str) -> None: ...
```

- `Context` 经同一运行时提供 `resources`、`register_resource_controller`、`resource_definitions`、`resource_definition`、`list_resources`、`watch_resources`、`apply_resource_intent`、`request_resource_reconcile`、`set_resource_session` 与 `purge_resource_namespace`；`CoreContext.shutdown_resources` 负责运行时关闭。
- `request_reconcile` 为已有资源排队一次调谐，不推进 generation / resourceVersion、不发事件；未知 kind 或资源、未注册控制器、未启动或已关闭的运行时静默忽略。投影控制器（如 `Session`、目录投影）在领域状态变化后用它刷新 status。
- `api.status` 按调谐快照的 `resource_version` 乐观写入；期间出现更新则抛 `ResourceConflict`，调谐标记过期并补跑一次，丢弃这次 status。`write_status` 在资源消失或版本不等时同样报 `ResourceConflict`。
- `api.apply` 让控制器创建、更新或删除其他资源或发动作，走同一条意图校验。
- `on_action` 返回字符串（通知文本）、`ViewRef`（打开视图）或 `None`；校验失败抛 `ActionRejected`，错误成为 `IntentReply.error`；其他异常记 `ERROR {category: "resource"}` 并回错误回执。`kind_level: true` 的动作不要求目标实例存在，按 kind 级键串行执行。
- `on_deleted` 在删除提交后异步通知，用于取消在途工作与释放外部资源。删除一次完成，不设终结器与 `deletionTimestamp`。
- 控制器可实现可选 `migrate(resource, api)`；返回 `{"spec": ..., "status": ...}` 时核心按当前 schema 校验并写回重盖章；返回 `None` 保留隔离行；删除可用 `api.apply` 发删除意图。没有该方法的控制器不处理隔离行。
- 契约层错误类型：`ResourceNotFound`、`ResourceConflict`、`ResourceValidationError`、`ActionRejected`、`MigrationError`；定义、控制器与迁移文件的坏声明沿用 `ContractViolation`。

## 资源目录

下列 kind 是插件面可见状态的完整枚举。资源类型全称为 `<所有者键>/<Kind>`；字段列出关键项，完整 schema 由插件 YAML 声明。视图列给出落点 surface；动作输入 schema 投影为表单。

### 会话与运行态

| 资源 | 类型与字段 | 动作 | 视图 | 作用域 / 保留 | 控制器 |
|:---|:---|:---|:---|:---|:---|
| `Session` | spec: `title`；status: `title, updated, turns, project{key,root,name}, cwd, model, compacting` | `open`、`new`（kind 级）、`rename`（输入 title）、`delete` | `overlay`（选择列表，搜索） | `assembly` / `ephemeral` | `sessions` 插件 + 驱动 |
| `Turn` | status: `session, state(idle/thinking/streaming/retrying/tool_running/waiting_approval/done/error/stopped), model, started_at, retry{reason,attempt}, rounds, model_calls, tool_calls, error{category,text}, closing` | `cancel` | `status`、`inbox`（错误态） | `session` / `ephemeral` | agent-loop 投影控制器 + 驱动 |
| `Approval` | spec: `session, call, tool, preview[nodes], facts{cwd,read_only}, question`；status: `decision(pending/allowed/denied/always)` | `allow`、`deny`、`always` | `bar`、`inbox`、`inspector` | `session` / `ephemeral` | agent-loop 投影控制器（loop 创建审批并等待动作） |
| `ToolCall` | spec: `session, call, tool, args`（`session` / `call` / `tool` 不可变）；status: `phase(running/succeeded/failed/denied/interrupted), headline, meta, detail, body[nodes], failed, duration, syntax` | — | `inline` | `session` / `ephemeral` | agent-loop 投影控制器 + 工具呈现提供者（`ToolDisplay`） |
| `Change` | spec: `session, path, verb, added, removed, patch[nodes], order`；status: `turn` | — | `inspector`、`inline` | `session` / `ephemeral` | agent-loop 投影控制器 + 驱动 |
| `Task` | spec: `command, cwd, session`；status: `state(running/exited/failed/stopped), exit_code, started_at, finished_at, log_tail` | `stop` | `inspector`、`inbox`（运行/失败态） | `assembly` / `ephemeral` | `coco-tools` 后台任务控制器 |
| `SessionUsage` | status: `session, input_tokens, output_tokens, last_input_tokens, peak_input_tokens, context_window, headroom, calls` | — | `status`（`ctx`、`tok` 两段）、`inspector` | `session` / `ephemeral` | agent-loop 投影控制器 + 驱动 |
| `UsageRecord` | spec: `session, call, model, input_tokens, output_tokens, ts` | — | `overlay`、`inspector` | `session` / `ephemeral` | agent-loop 投影控制器 + 驱动 |
| `Notice` | spec/status: `tone(info/warning/error), text, source, session?, placement(inline/toast), dismissed` | `dismiss` | `inline`、`toast`、`inbox` | `assembly` / `ephemeral` | 核心内置 `NoticeController`；插件经资源 API 发布 |
| `StatusItem` | spec/status: `id, label, value, tone, slot(segment/badge), order` | — | `status`、`inspector` | `assembly` / `ephemeral` | 核心内置 `StatusItemController`；插件贡献条目 |

补充规则：

- `Turn` 只承载活动状态与计数；正文与思考的流式片段继续走总线事件。时长类显示由前端从 `started_at`、`finished_at` 与 `duration` 计算，减少 status 写入。
- `Session.status.compacting` 承载后台压缩标记；压缩结果、超限提醒与守卫提示等提示文本经既有通知/事件通道呈现；需要声明式瞬态通知的扩展控制器（auto-review、auto-learning、monitor）发布 `Notice` 资源。
- `ToolCall` 的 `headline / meta / detail / body / syntax / failed` 由工具呈现提供者（`ToolDisplay`）经投影控制器填进 status；`body` 由 `UiNode` 组成（文本、Markdown、代码、diff、图片），前端按能力降级。
- `ToolCall` 的历史从会话账本重放；资源实例只表示活动会话中的调用。
- `Approval`、`Task`、`Turn`（错误态）、`Notice` 在定义里声明 `inbox` 视图；收件箱由前端跨 runtime 聚合这些资源，不单设聚合资源。
- `Session` 是会话存储的投影，会话转录与元数据仍由 `coco-sessions` 存储持有。`Session.status.project` 用于前端分组；项目注册表是前端宿主状态。
- 本仓的定义 YAML 随所属发行版分发：`coco-sessions/resources/session.yaml`；`coco-agent/resources/{session_usage,turn,approval,tool_call,change,usage_record,model,provider,profile,command}.yaml`；`coco-tools/resources/task.yaml`；`coco-skill/resources/skill.yaml`。`core/Notice` 与 `core/StatusItem` 由核心资源运行时内置，不依赖外部定义文件。

### 目录与配置投影

| 资源 | 类型与字段 | 动作 | 视图 | 作用域 / 保留 | 控制器 |
|:---|:---|:---|:---|:---|:---|
| `Model` | `provider, name, wire_id, label, type, params{reasoning_effort,…}, meta{context_window, display_name}` | `select`（参数 `session`）、`set-effort`（参数 `level`） | `overlay`、`status` | `assembly` / `ephemeral` | `coco-agent` 目录投影控制器 |
| `Provider` | `name, type, url, secret_name, timeout, extra_body, models, layer(user/project)`；凭据值不进入资源 | `add-model`（输入表单）、`add-provider`（kind 级，输入表单） | `overlay` | `assembly` / `ephemeral` | `coco-agent` 目录投影控制器 |
| `Profile` | `name, summary`；status `current` | `select` | `overlay` | `assembly` / `ephemeral` | profile 注册表 + 目录投影控制器 + 驱动 |
| `Command` | `name, summary, source(runtime/plugin)` | `invoke`（参数 `arguments`） | `overlay` | `assembly` / `ephemeral` | 目录投影控制器 + 驱动 + 命令插件 |
| `Skill` | `name, description, path, source_dir, warnings, unchecked` | `load`（参数 `arguments`）、`check`（kind 级） | `overlay` | `assembly` / `ephemeral` | `coco-skill` 控制器 |

- 目录资源是配置、profile 与能力求解的只读投影，前端（`ResourceFront`）就绪后由目录投影控制器同步，配置重载或 profile 切换时重建。配置层、`state.yaml` 与 profile 文件仍是权威源。
- 表单字段由动作输入 schema 投影；提交校验失败时控制器抛 `ActionRejected`，回执错误文本由前端在原地重渲染。
- 当前选中项由投影上下文给出：`Session.status.model` 标记当前模型，`Profile.status.current` 标记当前 profile，前端不各存一份选择。
- 前端内置命令（如 `/export`、前端键位动作）由前端自行合并进补全与命令面板；`Command` 资源承载运行时命令与插件命令。
- 扩展插件的状态发布走核心内置 kind：`StatusItem` 承载状态带条目（auto-review、work-guard、auto-learning、monitor、instruction 均创建）；`Notice` 承载瞬态通知，由具备异步发布能力的 auto-review（deny/ask）、auto-learning（初始化失败/蒸馏完成）与 monitor（方向/失败）发布，work-guard 与 instruction 的同步钩子只发布 `StatusItem`。领域存储（转录、trace、记忆正文）保持权威。

## 核心资源运行时

### 定义加载与所有权

- 资源运行时属于核心 Context 与 runtime 生命周期，实现在 `coco.core.resources`（`definitions.py`、`store.py`、`migrations.py`、`runtime.py`）。`RealContext._resources()` 懒建 `ResourceRuntime`，装配关闭时 `shutdown_resources()` 调运行时关闭。
- 发现与规划期读取插件 `resource_files` 与 `migration_dir`，加载 YAML、计算 schema 哈希、注入发行版版本并完成静态校验；结果进入 `Plan.resources`。运行时启动时先注册核心内置 `core/Notice`、`core/StatusItem` 及内置控制器，再注册计划内的定义；重复全称类型在规划期拒绝。
- 插件 setup 期间经 `ctx.register_resource_controller(kind, controller)` 注册控制器，注册记在插件键下；`kind` 可为本地 kind 或全称 `owner/Kind`（owner 必须匹配）。控制器必须对应已声明定义，每种 kind 只允许一个控制器，重复控制器被拒；注册控制器时会触发隔离行的迁移处理。
- 所有权账本覆盖定义、控制器、watch 订阅、调谐 worker 与迁移声明。`dispose` / `dispose_owner` 按序：取消该 key 的 watch → 取消该 key 拥有的排队与在途调谐并等待退出 → 撤销控制器与定义 → 移除迁移声明 → 清除该 key 拥有的内存实例并对 ephemeral 实例广播删除。持久行保留（`session` / `durable`），插件重新 setup 时 `_restore_owner_locked` 恢复定义并重新加载持久行。
- `reload_sync` 为全部活动资源排队重调谐，已有资源实例与 watch 游标延续；`apply_plan` 在 profile 切换时撤下不再声明的 owner 定义与缓存，并注册新增 owner 的定义与持久行。插件定义文件与迁移目录在进程内视为不变。
- `start()` 启动运行时、处理隔离待办并为已加载资源触发首次重同步；`shutdown()` 停止接受意图、取消排队与在途调谐、关闭 watchers、停止轮询并关闭 store（SQLite 做 WAL checkpoint）。

### 存储与校验

- 统一存储接口 `_BaseStore`：无状态主目录时用 `MemoryStore`，否则用 `SQLiteStore`（`<state home>/resources/resources.db`，WAL 与 `busy_timeout`）。ephemeral 实例只留内存缓存；`session` / `durable` 实例经 SQLite 持久化并同步内存缓存。
- 写入事务步骤：校验意图与 YAML schema → 比较 `resource_version` → 分配新全局版本 → 盖章 `schema_version` / `schema_hash` → 写行或内存 → 提交 → 通知 watchers → 入队调谐 → 发总线事件。通知与事件都在提交之后，订阅者看到已提交状态。
- `create` 生成 uid 与 generation 1，status 按空映射校验（`required` 不强制）；`update` 要求完整 spec；`patch` 先按顶层字段替换再按完整 schema 校验；不可变字段变更被拒；spec 规范化后与旧值相同的写入幂等成功，不推进版本、不广播、不入队。
- `delete` 一次移除并记删除事件；`on_deleted` 异步调用。被隔离的行仍可用带匹配版本或当前版本的删除意图删除。
- status 只经控制器写入；`write_status` 校验 status schema，比较快照与当前 `resource_version`，不一致则抛 `ResourceConflict`，相同 status 不写不广播。并发 spec 更新使旧 status 写入冲突，调谐标记过期并补跑一次。

### 事件与 watch

- `list(kind, namespace, since?)` 返回实例快照与当前 `resource_version`，按 `(kind, namespace, name)` 排序；`since` 只返回 `resource_version > since` 的实例。`watch(handler, *, since=0, kind=None, namespace="")` 注册回调并重放版本大于 `since` 的历史事件，返回带 `cancel()` 的 `ResourceWatch`。断开重连先 list 再续 watch。
- 资源变更记录内存事件历史并通知本地 watchers（回调异常被隔离，不中断其他订阅）；`since` 游标随送达推进。资源变更发总线事件留痕；watch 通道直接送 `Resource` 对象。两路分离避免大对象在总线重复复制。
- 进程外提交由 `PRAGMA data_version` 检测，读路径与轮询循环（间隔 `RESOURCE_POLL_INTERVAL`）触发重新 list 并 diff 出 added / modified / deleted 事件送给本地 watchers；本进程 watcher 的实时推送只保证进程内。
- 前端重启或重连拿到完整快照（`FrontSnapshot.definitions` + list + watch）；定义变化（reload / profile 切换）时前端重新取定义帧与快照。

### 调谐与动作调度

- 工作队列按资源身份建 worker；触发源：创建、spec 变更（generation 推进）、启动重同步、`reload_sync`、`request_reconcile`、失败重试。排队去重：运行中的 worker 再被触发只标记补跑（`rerun`），未运行只置 `pending`，结束后最多补跑一次。
- 每种 kind 的并发度取定义的 `concurrency`（按 kind 建信号量）；失败按核心常量指数退避（`RESOURCE_BACKOFF_BASE`、`RESOURCE_BACKOFF_CAP`），成功后清零；除 `ResourceConflict` 外的失败记一条 `ERROR {category: "resource"}`，不中止其他资源。调谐写入 status 时快照过期即标脏补跑。
- status 写入不入队。删除只通知 `on_deleted`，不调谐已删除资源；`request_reconcile` 不改变 generation / resourceVersion，不发事件，只为已缓存资源排一次调谐。
- 动作先做静态校验（kind、动作名、控制器、输入 schema 与静态参数合并），失败立即回执且不入队；实例动作要求目标资源存在并按资源键加锁串行执行 `on_action`，kind 级动作（`kind_level: true`）按 kind 键加锁。动作结果字符串成为 `notice`，`ViewRef` 成为 `view`，`None` 为空回执；`ActionRejected` 与其他异常转成 `ok=False` 的错误回执。
- 启动流程：加载定义与迁移 → 加载持久行并执行升级与迁移 → 触发已加载资源的重同步 → 控制器创建初始 ephemeral 资源。
- 关闭：停止接受意图 → 取消队列与在途调谐 → 关闭 watchers → 停止轮询 → 关闭 SQLite 连接并做 WAL checkpoint。

## 持久化

### 作用域与保留级别

| 作用域 | 允许的保留级别 | 生命周期 |
|:---|:---|:---|
| `session` | `ephemeral`、`session` | ephemeral 随活动会话内存生命周期；session 随会话持久，会话删除时清除 |
| `assembly` | `ephemeral` | 随 runtime 进程生命周期，重启即丢 |
| `user` | `durable` | 跨会话与进程持久，显式删除才清 |

- 定义加载时校验组合；`session` 保留级别要求 `session` 作用域，`durable` 要求 `user` 作用域，`assembly` 只接受 `ephemeral`。
- session 作用域的实例属于一个会话命名空间；runtime 只加载当前活动会话命名空间的 session 保留行，切换会话时卸载离开的会话内存实例并加载进入的会话。ephemeral 实例随会话激活创建。
- `session` 保留行由会话生命周期所有者（驱动 / `sessions` 插件）在删除会话时调用命名空间清除接口删除：删除该 namespace 的行、广播删除、清内存。

### 存储结构

单库位于状态主目录 `<state home>/resources/resources.db`，打开时启用 WAL 与 `busy_timeout`。

```sql
CREATE TABLE resources (
  kind             TEXT NOT NULL,            -- <plugin-key>/<Kind>
  namespace        TEXT NOT NULL,
  name             TEXT NOT NULL,
  uid              TEXT NOT NULL,
  schema_version   TEXT NOT NULL,            -- 写入时的插件发行版版本
  schema_hash      TEXT NOT NULL,            -- 写入时的 spec / status schema 哈希
  labels           TEXT NOT NULL DEFAULT '{}',
  annotations      TEXT NOT NULL DEFAULT '{}',
  resource_version INTEGER NOT NULL,
  generation       INTEGER NOT NULL,
  created_at       REAL NOT NULL,
  spec             TEXT NOT NULL,
  status           TEXT NOT NULL,
  PRIMARY KEY (kind, namespace, name)
);

CREATE TABLE versions (
  id   INTEGER PRIMARY KEY CHECK (id = 1),
  next INTEGER NOT NULL
);

CREATE TABLE migrations (
  plugin         TEXT NOT NULL,
  direction      TEXT NOT NULL DEFAULT 'up',   -- up / down
  target_version TEXT NOT NULL,
  file           TEXT NOT NULL,
  checksum       TEXT NOT NULL,
  applied_at     REAL NOT NULL,
  PRIMARY KEY (plugin, direction, target_version, file)
);
```

- 每次变更在单个事务里读取并比较 `resource_version`、从 `versions` 取新号、盖章 `schema_version` / `schema_hash`、写行、提交。`resource_version` 全局单调递增，支撑 list-watch 游标。
- 事务提交后更新内存缓存、通知本地 watchers、入队调谐、发总线事件。SQLite 为持久实例的唯一恢复点。
- spec 与 status 以 JSON 存全文；内存缓存按身份索引，投影与校验只读缓存。
- 旧表的 `migrations` 表在打开时自动升级为带 `direction` 的版本，已有记录迁移为 `up`。
- 启动加载注册定义对应的行并按当前 schema 校验。未知 kind、校验失败或迁移未解决的行保留在库中原样，移出活动缓存与 watch，等待对应插件注册、迁移或清理；隔离行可通过控制器 `migrate` 或删除意图解除隔离。

### 启动、跨进程与清除

- 跨进程共享 user 作用域：WAL 支持并发读与单写者；写入以事务内版本比较拒绝冲突，返回 `ResourceConflict`。本进程写入即时通知 watcher；其他进程的提交通过 `PRAGMA data_version` 检测（读前版本检查与后台轮询）后重新 list 并 diff 出增量事件。实时推送只保证进程内，进程外前端经 runtime 端口接续 watch。
- 会话激活与离开：`set_session(namespace)` / `activate_session` 进入会话命名空间时加载该命名空间的 `session` 保留行并排队重调谐，离开时卸载该命名空间的会话内存实例并取消其 worker；`leave_session` 只离开不激活新会话。`purge_namespace(namespace)` 是核心接口，删除该 namespace 的 session 保留行、清掉该 namespace 的 ephemeral 内存实例、取消相关 worker 并广播删除事件；durable 行不做自动回收，由显式删除清除。

## 升级与迁移

### 版本判定与 schema 哈希

- 资源类型身份固定为 `<plugin-key>/<Kind>`，版本不进入身份。实例在写入时由核心盖章 `schema_version`（插件发行版版本）与 `schema_hash`。
- `schema_hash` 只对规范化后的 `spec` 与 `status` 字段定义做 SHA-256：字段名、类型、必填、可空、默认值、约束与嵌套字段。视图、动作标签、说明文字改动不改变哈希；字段增删改与约束变化改变哈希。
- 实例 `schema_version` 与当前定义 `version` 的比较决定升级或降级：
  1. **非降级（实例 version <= 当前定义 version）**：先按当前 schema 校验 spec / status；通过即保留，必要时重打戳为当前 `schema_version` 与 `schema_hash`（不要求 `schema_hash` 相同，也不执行迁移）。校验失败则按旧实例 `schema_version` 分组（PEP 440 升序），每组应用 up 迁移文件；全组终验通过后单事务写回并打戳，失败则整组回滚、原行保持并移入隔离，报一条 `ERROR {category: "resource"}`。
  2. **显式降级（实例 version > 当前定义 version，插件发行版回退）**：实例进入 down 组（按实例版本降序分组），对区间 `(当前定义 version, 实例 schema_version]` 执行配对的 down 迁移。待跑 down 存在时不以前置校验为条件——即使当前 schema 仍能校验该行，也先执行 down（用于删除高版本新增的行、移除新增字段等清理），再按当前 schema 终验；仅当该区间没有待跑目录或文件时，当前 schema 校验通过即只重打戳。缺配对 down、执行出错或终验失败时整组回滚、原行保持并移入隔离，报一条 `ERROR {category: "resource"}`。非降级实例不执行 down。
  3. 非降级成功的 up 组与降级成功的 down 组都在全部文件执行完毕后按当前 schema 终验一次，通过则单次事务写回并盖章 `schema_version` 与 `schema_hash`（spec 变化时 `generation` 加 1）；每组的已应用文件按方向记录校验和。
- 隔离行可由控制器 `migrate(resource, api)` 处理：返回 `{"spec": ..., "status": ...}` 时核心校验并写回重盖章；返回 `None` 保留隔离；控制器可用 `api.apply` 发删除意图。
- 迁移在同一份工作集上按顺序应用，最终一次校验后提交；中途失败整组回滚，不会留下半迁移行。

### 迁移目录

插件类属性 `migration_dir` 声明相对插件包目录的迁移根目录（默认 `migrations`，`None` 或空串关闭）；目录按目标插件版本分子目录，目录内现有 `.yaml` 与 `.sql` 是 up 文件，按文件名排序执行，两种格式在同一版本目录内按文件名混排：

```text
packages/coco-bookmarks/
  resources/
    bookmark.yaml
  migrations/
    0.3.0/
      0001-url.yaml
    0.4.0/
      0001-tags.sql
      0001-tags.down.sql
      0002-status.yaml
      0002-status.down.yaml
```

- 版本子目录名须为合法 PEP 440 版本，可高于插件发行版版本；重复版本目录、非目录条目与非法扩展名在规划期拒绝。
- down 文件是与 up 文件同主体配对的 `<stem>.down.yaml` 或 `<stem>.down.sql`（如 `0001-tags.sql` 配对 `0001-tags.down.sql`）；每个 up 文件可选配一个 down，缺 down 视为该文件不可回退。规划期拒绝孤立 down 文件、重复 up 主体、重复 down、非法扩展名与坏 YAML down（同一封闭操作集与 kind 校验）。
- up 待跑文件：目标版本 `target_version > 旧实例 schema_version` 且 `target_version <= 当前定义 version`，版本目录按 PEP 440 升序、目录内文件按文件名字典序累积应用。
- down 待跑文件：当前定义 `version < target_version <= 旧实例 schema_version`，版本目录按 PEP 440 降序，目录内按 up 文件排序逆序取配对 down 文件；区间内某个 up 文件缺配对 down 时该组不可回退并报 `MigrationError`。
- 规划期校验目录结构、版本合法性、YAML 迁移语法、操作合法性与 kind 声明；SQL 文件在应用时由隔离数据库执行并捕获语法或约束错误。
- 已应用迁移记为不可变：`migrations` 表记录插件、方向（`up` / `down`）、目标版本、文件名、文件 SHA-256 校验和及时间；加载与执行时发现已应用文件校验和变化会报一次 `ERROR {category: "resource"}` 并跳过该迁移（up 与 down 独立记录与校验）。

### YAML 迁移

YAML 文件声明目标 kind 与封闭操作集，操作只作用于 `spec.` / `status.` 下的映射路径：

```yaml
# migrations/0.4.0/0002-status.yaml
kind: Bookmark
operations:
  - {op: move, from: spec.url, to: spec.href}
  - {op: default, path: spec.tags, value: []}
  - {op: map-values, path: spec.kind, mapping: {doc: docs, note: notes}}
  - {op: remove, path: spec.legacy_id}
  - {op: convert, path: spec.tags, to: list, separator: ","}
```

| 操作 | 语义 |
|:---|:---|
| `move` | 把 `from` 的值移到 `to`；源路径缺失时无操作 |
| `remove` | 删除 `path`；缺失时无操作 |
| `set` | 在 `path` 写入字面值 |
| `default` | 仅在 `path` 缺失或为 null 时写入字面值 |
| `map-values` | 按 `mapping` 查表替换 `path` 的值；可带 `default`，未命中且无默认时保持原值 |
| `wrap` | 把 `path` 的值包成对象 `{<field>: 原值}`，`field` 指定字段名 |
| `unwrap` | 从 `path` 的对象取 `<field>` 的值替换该对象 |
| `convert` | 白名单类型转换：`to` 取 `text`、`int`、`float`、`bool`、`list`；转 `list` 可配 `separator` |

- 文件声明 `kind` 或 `kinds`（恰一）；`kind` 写本地 kind，`kinds` 列表可声明多个；缺失、同时出现、未知键或未声明的 kind 在规划期拒绝。
- 路径只支持映射键，不支持数组下标；单行转换失败或结果不合当前 schema 时该组回滚并隔离。down YAML 复用同一操作集与 kind 校验。

### SQL 迁移

SQL 文件在每组的隔离内存 SQLite 数据库上执行，核心把该组实例装载为固定表：

```sql
CREATE TABLE resources (
  kind           TEXT NOT NULL,   -- 本地 kind
  namespace      TEXT NOT NULL,
  name           TEXT NOT NULL,
  schema_version TEXT NOT NULL,
  spec           TEXT NOT NULL,   -- JSON 文本
  status         TEXT NOT NULL    -- JSON 文本
);
```

```sql
-- migrations/0.4.0/0001-tags.sql
UPDATE resources
SET spec = json_set(
  json_remove(spec, '$.url'),
  '$.href', json_extract(spec, '$.url')
)
WHERE kind = 'Bookmark' AND json_extract(spec, '$.url') IS NOT NULL;
```

- SQL 可 `SELECT`、`UPDATE`、`INSERT`、`DELETE` 该表，也可使用临时表、索引、视图、触发器与 SQLite 函数（`json_set`、`json_extract`、`json_remove` 等）。
- 隔离数据库与核心存储连接分离，通过 SQLite authorizer 只放行该 `resources` 表与临时对象，屏蔽 `sqlite_*` 系统目录；SQL 无法访问核心库的其他表。每文件在事务内执行，出错回滚该组并隔离。
- 文件执行结束后核心读回 `resources` 表：保留行更新 spec / status（`schema_version` 列写回后仍按当前定义打戳），删除行从存储移除，新增行按正常创建规则生成 uid、generation 与版本并盖章；重复主键、非法 JSON 或非对象的 spec / status 报 `MigrationError`。
- 同一组内 YAML 与 SQL 文件按顺序作用于同一工作集；全组结束按当前 schema 校验所有行，再经单次 `replace_rows` 事务写回；任一步失败整组回滚并隔离。

## 视图与通用前端

### 落点与组件

视图声明是 YAML 数据，由核心规范化为冻结的视图数据类，只含字符串、数字、布尔、元组与映射，跨线程与进程 wire 安全。视图项由名称、落点 surface 与组件组成：

| surface | 语义 | TUI 映射 | GUI 映射 |
|:---|:---|:---|:---|
| `bar` | 停靠的操作栏 | 输入框上方栏 | 输入坞上方审批条 |
| `overlay` | 浮动选择、表单、详情 | 浮动层 | 输入卡内联菜单或模态对话框 |
| `inline` | 记录区 / 铁轨块 | 转写区与铁轨块 | 转写区卡片 |
| `toast` | 瞬态通知 | 通知行 | SnackBar toast |
| `status` | 状态带段或徽标 | 状态带段 | 状态条段 |
| `inspector` | 侧栏信息区 | 查看浮层 | 右侧上下文栏 |
| `inbox` | 待处理项 | 列表浮层 | 收件箱列表与详情 |

组件词汇保持闭集：

| 组件 | 字段 |
|:---|:---|
| `list` | `title`、`columns`（标签、绑定、格式、宽度）、`search`、`row_action`、`kind_actions`、`empty` |
| `form` | `title`、`fields`（名、标签、类型、占位、密钥掩码、选项绑定）、`submit_action`、`body` |
| `detail` | `title`、`sections`（标题、字段：标签、绑定、格式、tone） |
| `bar` | `title`、`question`、`body`、动作引用 |
| `inline` | `role`、`tone`、`headline`、`meta`、`body`（节点绑定）、`detail`、`failed`、`duration`、`syntax` |
| `status` | `label`、`value`、`tone`、`slot(segment/badge)`、`order` |
| `inspector` | `title`、字段 / 表格 / 节点；前端按 kind 分组 |
| `inbox` | `category(decision/done/failed)`、`title`、`summary`、`detail`、动作引用 |

- 字段绑定写作 `{spec.path}` 与 `{status.path}` 插值加封闭格式枚举：`plain`、`markdown`、`code`、`diff`、`image`、`nodes`、`timestamp`、`duration`、`bytes`、`tokens`。恰好一个占位符的绑定保留原始值（数字、布尔、节点与列表不被字符串化），混合模板按文本形式插值。
- 条件字段 `when` 只支持单路径真值或等值判断。视图不引入模板表达式或求值器；计算值由控制器写进 status。
- 富内容字段类型为 `nodes`，值为 `UiNode`（文本、Markdown、代码、diff、图片，各带纯文本回退），复用共享的 `UiTone`、`UiRole`、`UiNode` 与 `UiCapabilities`。
- 动作按钮的键位提示经前端键位配置解析；同一动作在 TUI 与 GUI 的键位可以不同。`FrontKernel.action_form` 把动作输入 schema 投影为通用 `form` 视图，前端不按功能写表单。

### 投影、能力协商与交互

- 契约层提供确定性投影 `project(definition, resources, capabilities, context) -> tuple[ProjectedView, ...]`，返回 `ProjectedView(kind, view, surface, component, namespace, name, title, data, context)`。`ProjectionContext` 携带当前会话、当前模型、当前 profile，取自运行时资源（`Session.status.model`、`Profile.status.current`）；两端传入同一上下文，投影结果一致。
- 集合视图（`list`）把匹配资源按 `(namespace, name)` 排序后合成一行集合，每行带身份、版本、`cells`、`values`、`current` 标记；其他组件对每个资源各产出一个投影视图。视图声明顺序保留；`when` 不匹配的资源不投影。
- 前端能力 `UiCapabilities(front, nodes, mouse, modal)` 声明支持的节点种类与交互能力；TUI 支持 `text / markdown / code / diff`，GUI 额外支持 `image`；不支持的节点经 `adapt_nodes` / `fallback()` 降级为带 tone 的纯文本。所有前端都支持全部 surface，差异只在节点丰富度与控件形态。
- 打开视图按引用进行：命令与动作回执携带 `ViewRef`（kind、namespace、资源名或集合、视图名、参数），前端按定义投影并挂载对应 surface；前端不按功能名硬编码面板。
- 用户操作（行选择、按钮、表单提交、按键）回发 `ResourceIntent`。动作回执携带错误文本时前端在原地重渲染表单；携带 `ViewRef` 时打开下一个视图；携带通知文本时渲染为 `Notice` 或 toast。
- 搜索过滤文本、选中行、焦点、折叠、滚动位置、未提交表单草稿属于前端本地状态。

### 共享前端内核与渲染器

- `coco.agent.front_kernel.FrontKernel` 是 TUI、行模式与 Flet 共用的前端消费内核：按 runtime 保存定义帧、list 快照、watch 增量与快照上下文；`apply_definitions` / `apply_snapshot` / `apply_resource_event` 更新视图状态；`context(runtime)` 从资源推导 `ProjectionContext`；`project_runtime` / `views` / `aggregate(surface)` / `items(surface)` 产出带 runtime 前缀身份的 `KernelView` 与 `AggregatedItem`；`resolve_view_ref` 按 `ViewRef` 查视图；`intent_for` / `action_form` 构造动作意图与表单。身份格式为 `runtime:kind/view` 与 `runtime:kind/namespace/name/view`，跨 runtime 不冲突。
- `coco.agent.front.FrontHost` 是共享前端宿主：`provides` 只提供 `ResourceFront`；`setup` 调 `ctx.provide(ResourceFront, "ui", self)`、读取 `ctx.resource_definitions()`、调用子类 `_start`、订阅对话事件与资源动作事件，并提供资源意图服务器 `_serve`（子类以 `ctx.task` 启动：`ctx.apply_resource_intent`，回复交给 `show_intent_reply`，失败重渲染、`ViewRef` 打开下一视图、notice 作为通知）；`_on_action_event` 把资源控制器发出的动作事件转成驱动命令。`DriverChannel` 是 `coco-agent` 的内部驱动协议，`FrontHost` 不提供它；`cli._drive` 先 `try_select(DriverChannel)`，无实现时回退 `ctx.select(ResourceFront)`。`ChatUI` 提供 `ApprovalSeat`（行模式与无头装配的内部审批接缝）并继承 `ResourceFront`；交互式资源前端走 `Approval` 资源的 status 与动作。
- TUI（`coco.agent.tui` + `tui_render`）是资源消费者：`ChatApp` 持有 `FrontKernel(TUI_CAPABILITIES)`，启动时接收定义、list 快照与 `resource_version`，经 `ctx.watch_resources` 接收增量；`tui_render.render_view` 把全部 surface / component 映射为 Rich / Textual 呈现（`render_list`、`render_form`、`render_detail`、`render_bar`、`render_inline`、`render_status`、`render_inspector`、`render_inbox`）；`refresh_surfaces` 渲染 `bar / inline / inspector / toast / inbox` 视图与 `overlay`（`status` 视图只在状态带渲染），`open_kind_surface` 按 kind 提示打开浮层，`open_view_ref` 挂载回执视图，行选择/动作/表单经 `Bridge.resource_intent` 回发意图；`y / n / a` 落到挂起 `bar` 视图的动作键上。
- Flet（`coco.flet`）是资源消费者：`FletUI` 继承 `FrontHost`，`FrontController` 持有 `FrontKernel(GUI_CAPABILITIES)`；定义取自 `FrontSnapshot.definitions`，初始快照与周期对账经 `port.list_resources()`，`FrontEvent.resource` 增量经 `port.subscribe` 送入 kernel（本地运行时由 `RuntimeFrontHost` 的 `ctx.watch_resources` 转发，进程运行时来自 wire 帧），`sync_resources` 对 list 与缓存做 diff 补充；`FrontController` 不直接调用 `resource_definitions()` 或 `watch_resources()`。`resource_views.render_view` 把全部组件映射到 Flet 控件；`status.py` 按 `status.yaml` 排序 status surface 视图并合并工作区 chrome；`inbox.py` 与 Inspector 聚合 `inbox` / `inspector` surface 视图并按 kind 分组；`consume_toasts` 消费 `toast` surface；`open_view_ref`、`trigger_action`、`submit_intent` 回发意图。会话标签、工作区布局、编辑器、笔记、草稿与项目注册表留在 Flet 前端或宿主状态。

### 前端边界

| 内容 | 归属 |
|:---|:---|
| 资源定义、控制器、调谐、存储、watch、迁移 | 核心与插件 |
| 对话提示词输入通道、取消回合 | runtime 端口输入通道；`Turn.cancel` 动作与输入通道等价 |
| 斜杠命令执行 | `Command` 资源动作；前端内置命令由前端处理 |
| 对话账本与流式事件（正文、思考、工具结果文本、回合事件） | 总线事件与会话存储；块渲染与资源视图共用节点原语与色调 |
| 工具行显示数据 | 工具呈现提供者经 `ToolDisplay` 输出，投影控制器写入 `ToolCall.status`；账本与导出保留原始结果文本 |
| 审批、通知与状态段 | 由 `Approval`、`Notice`、`StatusItem` 与 `Turn` / `SessionUsage` 等资源投影驱动；动作经意图提交 |
| 草稿、输入历史、补全候选、附件路径提示 | 前端本地状态 |
| 编辑器标签、文件内容、diff 基线、LSP 诊断、文件树 | GUI 前端本地或宿主状态 |
| 笔记、工作区布局与停靠、主题、语言、窗口偏好 | GUI 前端本地状态与自身状态文件 |
| `keymap.yaml`、`status.yaml` 布局 | 前端配置；标准段值取自 status surface 视图与 `StatusItem` |
| 项目注册表 | GUI 宿主状态（`ProjectRegistry` 与 `state.yaml`）；资源目录不含项目 kind |
| runtime 身份、`FrontSnapshot`、`FrontEvent`、跨进程 wire 帧 | 宿主与传输层信封；资源按 runtime 分区提供定义帧、list-watch 帧、意图与 `ViewRef` 帧 |

### 多 runtime 与跨进程

- 每个 runtime 提供独立的定义帧、资源 list-watch 与意图入口。进程内前端经共享前端内核与 `RuntimePort` 的资源方法接入，进程外前端经 runtime 端口与 wire 帧接入。
- `coco.api.front` 定义 `DefinitionFrame`、`ResourceSnapshotFrame`、`ResourceEventFrame`、`IntentFrame`、`IntentReplyFrame`、`ViewRefFrame` 与 `FrontSnapshot.definitions`；`RuntimePort` 暴露 `resources`、`resource_definitions()`、`list_resources()`、`watch_resources()`、`apply_resource_intent()`；进程运行时经换行分隔 JSON stdio 帧编解码定义、资源、事件、意图与回执。
- 前端跨 runtime 的资源身份带 runtime 前缀；`FrontKernel.items(surface)` 从各 runtime 声明对应 surface 视图的资源聚合收件箱、Inspector 与状态条，不另设聚合资源。
- 对话流式事件、会话账本与 runtime 快照沿用既有通道；资源通道承载声明式状态与操作。

## 与现有机制的关系

| 现有机制 | 现状 |
|:---|:---|
| `PanelSpec` / `Panel` / `PanelView` 与 `agent-panels` | 已退场；面板契约由资源定义与视图取代，审批、会话、模型、profile 面板语义在对应资源控制器中，前端保留 surface 与组件渲染器 |
| `UiSpec` / `ToolView` | 已退场；`coco-tools` 的呈现提供者改为中性 `ToolDisplay` 数据与内部 `ToolDisplaySpec.tool_view` hook，投影控制器向 `ToolCall` 资源填 status 字段，前端用统一的 `inline` 视图渲染轨行与折叠体 |
| `Console` / `Gate` / `PanelHost` | 已退场；状态报告、审批与面板回程由资源 status、动作与 `IntentReply` 承接；`coco-agent` 内部以 `DriverChannel` / `ApprovalSeat` 连接驱动与无审批面前端，交互前端只提供 `ResourceFront` |
| `coco.api.ui` | 只保留共享呈现词表与能力原语：`UiRole`、`UiTone`、`NodeFormat`、`UiText` / `UiCode` / `UiDiff` / `UiImage`、`UiNode`、`UiCapabilities`、`adapt_nodes`、`node_fallback`、`node_kind` |
| 状态带（`statusbar`、`status.yaml`） | 布局配置留在前端；标准段值取自 `status` surface 视图与 `StatusItem` |
| `RuntimeFrontHost` / `RuntimePort` / `FrontSnapshot` / `FrontEvent` | 保留事件与快照通道；补充定义帧、资源快照/事件帧、意图、回执与 `ViewRef` 通道，移除旧面板通道 |
| 会话存储与 `Sessions` 能力（`coco-sessions`） | 仍是转录与会话元数据权威源；`Session` 资源是投影，动作调用存储与驱动 |
| 模型目录与配置层（`catalogue`、`provider` 节、`state.yaml`） | 仍是配置权威源；`Model` / `Provider` 资源是投影，动作写配置层并刷新 |
| Profile 注册表与 `core.profile` | 保持不变；`Profile` 资源是投影，`select` 写配置并重启 |
| `CommandsSpec` / `CommandPlugin` | 保持不变；`Command` 资源投影命令并提供 `invoke` |
| `coco-skill`、`coco-auto-review`、`coco-tools` 后台任务 | 分别投影 `Skill`、`StatusItem` / `Notice`、`Task`；领域机制保持不变 |
| 对话事件与账本、流式输出 | 保持现有总线与会话存储；沿用节点原语渲染 |
| 前端本地状态 | 留在前端或前端宿主，不进入资源存储 |

## 明确不做

- 不实现完整 Kubernetes API 机器：无 etcd / raft、准入 webhook、RBAC、标签选择器、终结器与软删除、API 聚合。
- 资源定义不携带 `group`、`api_version` 或每类型独立版本号；版本只取发行版版本，类型身份由插件键限定。
- 不引入模板表达式、CEL 或任意求值器；视图绑定限于路径插值、封闭格式与单字段条件。
- 不提供前端按功能编写的控件或面板注册；新增界面能力通过新增组件原语与定义声明完成。
- 资源存储不承载流式 token 增量、正文与思考片段；这些继续走总线事件与会话账本。
- 编辑器、工作区布局、笔记、草稿、键位与状态带布局属于前端或其宿主状态，不进入资源目录。
- SQL 迁移只在隔离数据库内执行，不向插件开放核心资源库的任意 DDL 或跨表访问。
- 不提供跨网络多租户 API 服务；资源接口只服务 runtime 端口与本地 IPC。

## 验收

| 检验 | 结果 |
|:---|:---|
| 前端不含按功能编写的面板与工具视图代码 | 审批、会话、模型、profile、变更、任务、用量与状态段均由定义与视图驱动，两端共用 surface 与组件渲染器 |
| YAML 定义规划期校验 | 坏 YAML、未知字段、重复全称类型、坏作用域/保留组合、视图绑定不存在字段、坏动作与坏迁移目录在规划期或注册期失败 |
| 版本来源 | 插件版本取入口点分发元数据，与 `pyproject.toml` 版本一致；实例落库带 `schema_version` 与 `schema_hash` |
| 非法意图被核心拒绝 | 未知 kind、未知动作、字段类型、未知字段、不可变字段、版本冲突均回可读错误，资源不变 |
| spec 与 status 分权 | spec 写入推进 generation 并入队；status 写入只广播；陈旧 status 写入冲突后重调谐 |
| 调谐合并与退避 | 同一资源多次触发只跑一次加一次补跑；失败退避、成功清零；dispose 取消待跑与在途 |
| 所有权清理 | dispose 撤销定义、控制器、订阅、任务与内存实例；持久行保留 |
| 持久化语义 | ephemeral 重启清空；session 保留行按活动会话加载、删除会话时清除；durable 跨进程保留 |
| SQLite 事务与并发 | 单事务递增 resourceVersion；跨进程冲突返回 `ResourceConflict`；WAL 读写不损坏数据 |
| 迁移顺序与回滚 | up 版本目录按 PEP 440 升序、文件按名升序，YAML 与 SQL 在同一工作集按序生效；失败整组回滚并隔离 |
| 显式降级 | 实例 `schema_version` 高于当前定义 `version` 时，区间 `(定义, 实例]` 的配对 down 按 PEP 440 降序、up 文件逆序执行；有 down 待跑时不以当前 schema 校验通过为前置，终验通过单事务写回打戳；缺 down 或失败整组回滚并隔离 |
| SQL 隔离 | SQL 只看到并改写隔离库的 `resources` 表；新增、删除与改写结果经当前 schema 校验后单事务写回 |
| 迁移留痕 | `migrations` 按 `direction`（up / down）记录校验和；已应用文件被修改时报错并跳过 |
| 投影一致与降级 | 同一资源在 TUI、GUI 与进程外前端投影结果一致；不支持节点降级为纯文本回退 |
| 领域存储权威 | 转录、trace、记忆正文仍写入所属插件存储；资源层不写这些文件 |
| 聚合无专用 kind | 收件箱、Inspector 与状态条由声明对应 surface 视图的资源聚合 |
| 前端本地状态不落资源 | 草稿、编辑器、工作区、笔记与项目注册表不出现在资源存储中 |
