Title: coco 资源层设计（字段契约与 UI 呈现独立）
Author(s): gemo
Last updated: 2026-12-22
Status: 已实现

本文描述已实现的资源层：资源定义只描述数据与领域行为，以插件包内的 YAML 声明，资源类型由插件键限定，版本取自发行版 `pyproject.toml` 版本；核心提供存储、校验、watch、调谐、动作分发与迁移调度。视图布局、格式、标签、颜色、键位、导航、状态栏组合与能力协商全部属于各 UI 发行版；UI 作为独立消费者通过带版本的运行时协议读取普通资源字段并本地呈现。实现以代码为准，本文与当前实现同步。

## 定位与判据

核心只承载资源机制与契约（定义加载与静态校验、存储、watch、调谐、动作分发与迁移调度）；业务资源 kind 由所属插件以 YAML 声明定义、以 Python 实现控制器，资源状态由控制器经 reconcile / status / 动作维护。资源契约只有字段与动作，不含视图定义、UI 节点树或能力描述；TUI 与 Flet 各自拥有呈现清单与渲染器，只经资源协议消费定义、list-watch 数据并回发意图。核心内置通用通知与状态 kind（`core/Notice`、`core/StatusItem`），供插件与控制器经资源 API 发布，本身也只含领域字段。

判据沿用核心判据：

1. 资源存储、校验、watch、调谐队列、动作分发与迁移调度是插件做资源前必须存在的机制，归核心。核心不认识业务名词。
2. 业务资源定义由所属插件以 YAML 声明；通用通知与状态 kind 由核心资源运行时内置。
3. 资源只承载数据与行为，呈现全部属于 UI；显示层永不权威：模型读到、账本保存、导出携带的内容始终来自原路径。

## 流程图

```mermaid
flowchart LR
    front[TUI / Flet 独立 UI 进程] -->|资源协议 list / watch| api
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

    watch -->|ResourceEvent| front
    pkg --> ctrl
```

## 概念

| 概念 | 含义 |
|:---|:---|
| 资源定义（ResourceDefinition） | YAML 声明经核心规范化后的类型定义：所有者插件键、本地 kind、作用域、保留级别、spec / status schema、动作、不可变字段、并发度、发行版版本与 schema 哈希 |
| 资源类型 | 全称 `<plugin-key>/<Kind>`；插件键限定归属，版本不进入类型身份 |
| 资源实例（Resource） | 一个对象：`kind`（全称）、metadata、spec（期望状态）、status（观测状态） |
| 资源意图（ResourceIntent） | 唯一写路径：create / update / patch / delete / action；经核心校验后路由，回执携带成功/失败、结构化错误、领域结果与受影响资源引用 |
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
- 规划期校验重复全称类型（含与核心内置 kind 冲突）、schema 字段定义、作用域与保留级别组合、动作重名、动作输入 schema、静态参数合法性、不可变字段存在性、迁移目录结构与 YAML 迁移内容；呈现类顶层键与动作呈现键作为未知键被拒绝；校验在 `resolve.solve` 末步完成，结果作为 `Plan.resources` 传入运行时。
- 定义与控制器一一对应，所有权记在注册者的插件键或运行时应用键下。`Notice`、`StatusItem` 属于通用通知与状态，由核心资源运行时以所有者 `core` 内置（全称类型 `core/Notice`、`core/StatusItem`），schema 只含领域字段。

`schema` 规范为 `SchemaSpec(spec=..., status=...)`，字段是 `FieldSpec` 元组（含类型、必填、可空、默认值、约束、`of` 与嵌套 `fields`）；动作是 `ActionSpec(name, kind_level, args, input)`，只含机器语义；动作结果类型为 `ActionResult` / `CommandResult`，资源引用为 `ResourceRef`。缺省 `schema_hash` 时由 `SchemaSpec.hash` 计算；字段名、类型、必填、可空、默认值、约束与嵌套定义进入哈希，动作与说明文字不进入。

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
actions:
  add:
    kind_level: true
    input:
      url: {type: text, required: true}
      title: {type: text, default: ""}
  open: {}
  remove: {}
```

定义只声明资源字段与动作输入；视图布局、字段标签、动作文案、键位与颜色由各 UI 发行版的呈现清单（如 `coco.agent.tui_presentation` 与 `coco.flet.presentation`）声明。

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

字段修饰符：`required`、`nullable`、`default`、值域与长度约束。默认值即生效值；未知字段拒绝；动作 `input` 使用同一字段词汇，足以让 UI 本地生成表单与列表列。动作参数由静态 `args` 与表单输入合并后按 schema 校验。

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
class ResourceRef:
    kind: str
    namespace: str = ""
    name: str = ""

@dataclass(frozen=True, slots=True)
class CommandResult:
    level: Literal["info", "warning", "error"] = "info"
    text: str = ""

@dataclass(frozen=True, slots=True)
class ActionResult:
    result: Any = None                        # 领域结果载荷
    resources: tuple[ResourceRef, ...] = ()   # 受影响资源

@dataclass(frozen=True, slots=True)
class IntentReply:
    request_id: str
    ok: bool
    error: str = ""                            # 可读错误消息
    error_code: str = ""                       # 结构化错误类别
    error_field: str = ""                      # 可选字段路径
    result: Any = None                         # 可选领域结果载荷
    resources: tuple[ResourceRef, ...] = ()

@dataclass(frozen=True, slots=True)
class ResourceEvent:
    op: Literal["added", "modified", "deleted"]
    resource: Resource
    resource_version: int
```

- 前端与插件只经 `ResourceIntent` 写资源。`update` / `patch` / `delete` 携带 `resource_version` 做乐观并发；未携带时按当前版本处理。`update` 要求完整 spec，`patch` 是 spec 顶层字段替换，合并后按完整 schema 校验；未知字段、类型错误、不可变字段修改都在核心被拒。spec 规范化后与旧值相同的写入幂等成功，不推进版本、不广播。
- `status` 不从意图写入，由控制器经 `ReconcileApi` 写入。核心校验 status schema；status 写入不推进 generation，不入队调谐；status 相同时不写不广播。
- 意图被拒时回 `IntentReply(ok=False, error=..., error_code=..., error_field=...)`，错误文本给字段路径、未知动作或版本冲突，资源保持不变。动作成功回 `ActionResult`：可选领域 `result`（例如 `Command` 调用的 `CommandResult`）与受影响资源引用 `resources`；UI 自行决定如何呈现 info / warning / error。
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
    ) -> ActionResult | CommandResult | Mapping[str, Any] | str | None: ...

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
- `on_action` 返回领域结果（`ActionResult`、`CommandResult`、映射、字符串）或 `None`；校验失败抛 `ActionRejected`，错误成为 `IntentReply.error` 并带 `error_code="rejected"`；其他异常记 `ERROR {category: "resource"}` 并回错误回执。`kind_level: true` 的动作不要求目标实例存在，按 kind 级键串行执行。
- `on_deleted` 在删除提交后异步通知，用于取消在途工作与释放外部资源。删除一次完成，不设终结器与 `deletionTimestamp`。
- 控制器可实现可选 `migrate(resource, api)`；返回 `{"spec": ..., "status": ...}` 时核心按当前 schema 校验并写回重盖章；返回 `None` 保留隔离行；删除可用 `api.apply` 发删除意图。没有该方法的控制器不处理隔离行。
- 契约层错误类型：`ResourceNotFound`、`ResourceConflict`、`ResourceValidationError`、`ResourceCursorExpired`、`ActionRejected`、`MigrationError`；定义、控制器与迁移文件的坏声明沿用 `ContractViolation`。

## 资源目录

下列 kind 是插件面可见状态的完整枚举。资源类型全称为 `<所有者键>/<Kind>`；字段列出关键项，完整 schema 由插件 YAML 声明。各 UI 发行版在自己的呈现清单里把 kind 与字段映射到布局与动作标签。

### 会话与运行态

| 资源 | 类型与字段 | 动作 | 作用域 / 保留 | 控制器 |
|:---|:---|:---|:---|:---|
| `Session` | spec: `title`；status: `title, updated, turns, project{key,root,name}, cwd, model, compacting` | `open`、`new`（kind 级）、`rename`（输入 title）、`delete` | `assembly` / `ephemeral` | `sessions` 插件 + 驱动 |
| `Turn` | status: `session, state(idle/thinking/streaming/retrying/tool_running/waiting_approval/done/error/stopped), model, started_at, retry{reason,attempt}, rounds, model_calls, tool_calls, error{category,text}, closing` | `cancel` | `session` / `ephemeral` | agent-loop 投影控制器 + 驱动 |
| `Approval` | spec: `session, call, tool, preview, facts{cwd,read_only}, question`；status: `decision(pending/allowed/denied/always)` | `allow`、`deny`、`always` | `session` / `ephemeral` | agent-loop 投影控制器（loop 创建审批并等待动作） |
| `ToolCall` | spec: `session, call, tool, args`（`session` / `call` / `tool` 不可变）；status: `phase(running/succeeded/failed/denied/interrupted), headline, meta, detail, body, failed, duration, syntax` | — | `session` / `ephemeral` | agent-loop 投影控制器 + 工具呈现提供者（`ToolDisplay`） |
| `Change` | spec: `session, path, verb, added, removed, patch, order`；status: `turn` | — | `session` / `ephemeral` | agent-loop 投影控制器 + 驱动 |
| `Task` | spec: `command, cwd, session`；status: `state(running/exited/failed/stopped), exit_code, started_at, finished_at, log_tail` | `stop` | `assembly` / `ephemeral` | `coco-tools` 后台任务控制器 |
| `SessionUsage` | status: `session, input_tokens, output_tokens, last_input_tokens, peak_input_tokens, context_window, headroom, calls` | — | `session` / `ephemeral` | agent-loop 投影控制器 + 驱动 |
| `UsageRecord` | spec: `session, call, model, input_tokens, output_tokens, ts` | — | `session` / `ephemeral` | agent-loop 投影控制器 + 驱动 |
| `Notice` | spec/status: `level(info/warning/error), text, source, session?, dismissed` | `dismiss` | `assembly` / `ephemeral` | 核心内置 `NoticeController`；插件经资源 API 发布 |
| `StatusItem` | spec/status: `id, value, active` | — | `assembly` / `ephemeral` | 核心内置 `StatusItemController`；插件贡献条目 |

补充规则：

- `Turn` 只承载活动状态与计数；正文与思考的流式片段继续走总线事件。时长类显示由前端从 `started_at`、`finished_at` 与 `duration` 计算，减少 status 写入。
- `Session.status.compacting` 承载后台压缩标记；后台压缩更新该领域资源并发 `sessions.compacting` 命名空间生命周期事件，不依赖 UI 回调；压缩结果、超限提醒与守卫提示等提示文本经既有通知/事件通道呈现；需要声明式通知的扩展控制器（auto-review、auto-learning、monitor）发布 `Notice` 资源。
- `ToolCall` 的 `headline / meta / detail / body / syntax / failed` 由工具数据提供者（`ToolDisplay`）经投影控制器填进 status；`body` 是纯文本，`syntax` 提示代码语言或 diff，UI 呈现清单决定如何格式化。
- `ToolCall` 的历史从会话账本重放；资源实例只表示活动会话中的调用。
- 收件箱等跨 runtime 聚合由各 UI 的呈现清单把 `Approval`、`Task`、`Turn`（错误态）、`Notice` 映射到自己的收件箱视图；资源定义不声明视图。
- `Session` 是会话存储的投影，会话转录与元数据仍由 `coco-sessions` 存储持有。`Session.status.project` 用于前端分组；项目注册表是前端宿主状态。
- 本仓的定义 YAML 随所属发行版分发：`coco-sessions/resources/session.yaml`；`coco-agent/resources/{session_usage,turn,approval,tool_call,change,usage_record,model,provider,profile,command}.yaml`；`coco-tools/resources/task.yaml`；`coco-skill/resources/skill.yaml`。`core/Notice` 与 `core/StatusItem` 由核心资源运行时内置，不依赖外部定义文件。

### 目录与配置投影

| 资源 | 类型与字段 | 动作 | 作用域 / 保留 | 控制器 |
|:---|:---|:---|:---|:---|
| `Model` | `provider, name, wire_id, type, params{reasoning_effort,…}, meta{context_window, display_name}` | `select`（参数 `session`）、`set-effort`（参数 `level`） | `assembly` / `ephemeral` | `coco-agent` 目录投影控制器 |
| `Provider` | `name, type, url, secret_name, timeout, extra_body, models, layer(user/project)`；凭据值不进入资源 | `add-model`（输入表单）、`add-provider`（kind 级，输入表单） | `assembly` / `ephemeral` | `coco-agent` 目录投影控制器 |
| `Profile` | `name, summary`；status `current` | `select` | `assembly` / `ephemeral` | profile 注册表 + 目录投影控制器 + 驱动 |
| `Command` | `name, summary, source(runtime/plugin)` | `invoke`（参数 `arguments`） | `assembly` / `ephemeral` | 目录投影控制器 + 驱动 + 命令插件 |
| `Skill` | `name, description, path, source_dir, warnings, unchecked` | `load`（参数 `arguments`）、`check`（kind 级） | `assembly` / `ephemeral` | `coco-skill` 控制器 |

- 目录资源是配置、profile 与能力求解的只读投影，前端（`ResourceFront`）就绪后由目录投影控制器同步，配置重载或 profile 切换时重建。配置层、`state.yaml` 与 profile 文件仍是权威源。
- 表单字段由 UI 从动作输入 schema 本地生成；提交校验失败时控制器抛 `ActionRejected`，结构化错误回执由 UI 在原地重渲染。
- 当前选中项由投影上下文给出：`Session.status.model` 标记当前模型，`Profile.status.current` 标记当前 profile，前端不各存一份选择。
- 前端内置命令（如 `/export`、前端键位动作）由前端自行合并进补全与命令面板；`Command` 资源承载运行时命令与插件命令。
- 扩展插件的状态发布走核心内置 kind：`StatusItem` 承载状态条目（auto-review、work-guard、auto-learning、monitor、instruction 均创建，字段为 `id / value / active`）；`Notice` 承载通知（`level / text / source / session / dismissed`），由具备异步发布能力的 auto-review（deny/ask）、auto-learning（初始化失败/蒸馏完成）与 monitor（方向/失败）发布，work-guard 与 instruction 的同步钩子只发布 `StatusItem`。各 UI 自行决定状态条位置、徽标样式与通知落点；领域存储（转录、trace、记忆正文）保持权威。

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

- `list(kind, namespace, since?)` 返回实例快照与当前 `resource_version`，按 `(kind, namespace, name)` 排序；`since` 只返回 `resource_version > since` 的实例。`watch(handler, *, since=0, kind=None, namespace="")` 注册回调并重放版本大于 `since` 的历史事件，返回带 `cancel()` 的 `ResourceWatch`。断开重连先 list 再续 watch。历史只保留最近 `RESOURCE_HISTORY_LIMIT` 条；`since` 小于保留窗口下界时抛 `ResourceCursorExpired`，调用方须重新 `list` 全量快照并以新版本续订。
- 资源变更记录有界内存事件历史（最近 `RESOURCE_HISTORY_LIMIT` 条；`purge_namespace` 清理该命名空间会话资源的旧条目但保留本次删除事件，离开会话清理对应条目，`shutdown` 清空）并通知本地 watchers（回调异常被隔离，不中断其他订阅）；`since` 游标随送达推进。资源变更发总线事件留痕；watch 通道直接送 `Resource` 对象。两路分离避免大对象在总线重复复制。
- 进程外提交由 `PRAGMA data_version` 检测，读路径与轮询循环（间隔 `RESOURCE_POLL_INTERVAL`）触发重新 list 并 diff 出 added / modified / deleted 事件送给本地 watchers；本进程 watcher 的实时推送只保证进程内。
- 前端重启或重连拿到完整快照（`FrontSnapshot.definitions` + list + watch）；定义变化（reload / profile 切换）时前端重新取定义帧与快照。

### 调谐与动作调度

- 工作队列按资源身份建 worker；触发源：创建、spec 变更（generation 推进）、启动重同步、`reload_sync`、`request_reconcile`、失败重试。排队去重：运行中的 worker 再被触发只标记补跑（`rerun`），未运行只置 `pending`，结束后最多补跑一次。
- 每种 kind 的并发度取定义的 `concurrency`（按 kind 建信号量）；失败按核心常量指数退避（`RESOURCE_BACKOFF_BASE`、`RESOURCE_BACKOFF_CAP`），成功后清零；除 `ResourceConflict` 外的失败记一条 `ERROR {category: "resource"}`，不中止其他资源。调谐写入 status 时快照过期即标脏补跑。
- status 写入不入队。删除只通知 `on_deleted`，不调谐已删除资源；`request_reconcile` 不改变 generation / resourceVersion，不发事件，只为已缓存资源排一次调谐。
- 动作先做静态校验（kind、动作名、控制器、输入 schema 与静态参数合并），失败立即回执且不入队；实例动作要求目标资源存在并按资源键加锁串行执行 `on_action`，kind 级动作（`kind_level: true`）按 kind 键加锁。动作结果成为 `IntentReply.result` 与 `IntentReply.resources`（领域结果载荷与受影响资源引用），`None` 为空回执；`ActionRejected` 与其他异常转成 `ok=False`、带 `error_code` 的结构化错误回执。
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

## UI 呈现与独立进程协议

### UI 呈现清单

呈现完全属于 UI 发行版：`coco.agent.presentation` 提供 UI 侧的视图数据模型、共享视图与动作表以及投影辅助，TUI 的清单在 `coco.agent.tui_presentation`（共享表加 TUI 专属 `ToolCall` inspector 视图），Flet 的清单在 `coco.flet.presentation`（共享表）。每个清单把资源 kind（全称或本地名）映射到自己的视图声明：落点、组件、字段绑定、格式、标签、动作文案、色调与键位。资源定义、YAML 与 wire 均不含视图、落点、组件、标签、色调、键位或能力协商数据。

- UI 清单绑定只读普通 `Resource` 的 `spec` / `status` 字段，在 UI 进程内解析；格式词汇是闭集：`plain`、`markdown`、`code`、`diff`、`timestamp`、`duration`、`bytes`、`tokens`（`SCALAR_FORMATS` / `BODY_FORMATS` 划分标量显示与正文）；正文的代码语言或 diff 选择走独立的 `syntax` 字段/绑定（如 `format="code", syntax="{status.syntax}"`），语言名不作为 format。恰好一个占位符保留原值，混合模板按文本插值。条件只支持单路径真值或等值判断。
- 集合视图把匹配资源按 `(namespace, name)` 排序后合成行，每行带身份、版本、`cells`、`values`、`current`；其他组件对每个资源各产出一份 UI 侧投影结果。`IntentReply.result`（如 `CommandResult`）与 `errors` 的呈现由 UI 决定。
- TUI（`coco.agent.tui` + `tui_render`）与 Flet（`coco.flet`）各自持有 `FrontKernel(manifest)`：按 runtime 保存定义帧、list 快照、watch 增量与上下文，`views` / `aggregate` / `items` 本地投影出带 runtime 前缀身份的视图，`action_form` 从动作输入 schema 生成通用表单。搜索文本、选中行、草稿、折叠、滚动与打开的浮层等状态留在 UI 进程。
- 资源只经运行时协议进入 UI：定义（字段与动作输入 schema）、资源快照、list/watch 增量、意图、动作结果、对话事件、审批与 runtime 身份。`coco.api.front` 定义 `RuntimeRef`、`FrontEvent`、`ApprovalRequest`、`FrontSnapshot`（仅含身份、任务、上下文窗口与字段级定义）、`RuntimePort` / `RuntimeHost` / `FrontPort`，以及 `DefinitionFrame`、`ResourceSnapshotFrame`、`ResourceEventFrame`、`IntentFrame`、`IntentReplyFrame`。`RuntimePort` 暴露 `resources`、`resource_definitions()`、`list_resources()`、`watch_resources()`、`apply_resource_intent()`。
- 进程运行时（`coco.agent.runtime.daemon` + `ProcessRuntimeHost`）经换行分隔 JSON 与 UI 进程通信，wire 版本在每帧 `wire` 字段声明；帧只携带字段级定义、普通资源 metadata/spec/status、意图与动作结果。runtime 不知道附着 UI 的工具包、布局或能力；多个 UI 可各自消费同一 runtime 的资源通道独立呈现。
- 断线重连按资源版本游标恢复：先以 `list(kind, namespace, since)` 取回游标之后变更的实例，再以 `watch(..., since=cursor)` 续订增量；核心运行时对早于保留窗口的游标抛 `ResourceCursorExpired`，调用方重新取全量快照并以新版本续订；进程端口对游标之前缺失的事件从当前快照合成增量补放。资源实例以 `resource_version` 全局单调递增。
- 跨 runtime 聚合（收件箱、Inspector、状态条）由各 UI 自己的清单投影后按 runtime 前缀身份汇总，不设专用聚合资源。

### 归属边界

| 内容 | 归属 |
|:---|:---|
| 资源定义、控制器、调谐、存储、watch、迁移 | 核心与插件 |
| 对话提示词输入通道、取消回合 | runtime 端口输入通道；`Turn.cancel` 动作与输入通道等价 |
| 斜杠命令执行 | `Command` 资源动作；前端内置命令由 UI 处理 |
| 对话账本与流式事件（正文、思考、工具结果文本、回合事件） | 总线事件与会话存储 |
| 工具调用显示数据 | 工具数据提供者经 `ToolDisplay` 输出，投影控制器写入 `ToolCall.status`；账本与导出保留原始结果文本 |
| 审批、通知与状态条目 | `Approval`、`Notice`、`StatusItem` 与 `Turn` / `SessionUsage` 等资源字段；UI 自己的清单决定落点与样式，动作经意图提交 |
| 视图布局、格式、标签、色调、键位、导航、状态栏组合 | 各 UI 发行版的呈现清单与渲染器 |
| 草稿、输入历史、选中行、过滤文本、滚动位置、打开的浮层 | UI 进程本地状态 |
| 编辑器标签、文件内容、diff 基线、LSP 诊断、文件树 | GUI 前端本地或宿主状态 |
| 笔记、工作区布局与停靠、主题、语言、窗口偏好 | GUI 前端本地状态与自身状态文件 |
| `keymap.yaml`、`status.yaml` 布局 | UI 配置；标准段值由 UI 清单从资源投影 |
| 项目注册表 | GUI 宿主状态（`ProjectRegistry` 与 `state.yaml`）；资源目录不含项目 kind |
| runtime 身份、`FrontSnapshot`、`FrontEvent`、跨进程 wire 帧 | 运行时协议信封：字段级定义、资源快照/增量、意图、动作结果与对话事件 |

## 与现有机制的关系

| 现有机制 | 现状 |
|:---|:---|
| 旧面板契约与 `agent-panels` | 已退场；面板语义由资源字段、动作与各 UI 呈现清单承接，UI 保留自己的布局与渲染器 |
| 旧工具视图与呈现契约 | 已退场；`coco-tools` 的工具数据提供者改为中性 `ToolDisplay` 数据与内部 `ToolDisplaySpec.tool_view` hook，投影控制器向 `ToolCall` 资源填 status 字段，UI 用本地清单格式化轨行与折叠体 |
| 旧控制台 / 门槛 / 面板宿主 | 已退场；状态报告、审批与面板回程由资源 status、动作与 `IntentReply` 承接；`coco-agent` 内部以 `DriverChannel` / `ApprovalSeat` 连接驱动与无审批面前端，交互前端只提供 `ResourceFront` |
| 旧共享 UI 词表模块 | 已移除；`coco-api` 不再携带任何 UI 节点词表、视图或能力协商原语 |
| 状态带（`statusbar`、`status.yaml`） | 布局配置留在前端；标准段值由 UI 清单从资源字段投影并合并 `StatusItem` |
| `RuntimeFrontHost` / `RuntimePort` / `FrontSnapshot` / `FrontEvent` | 保留事件与快照通道；份定义帧、资源快照/事件帧、意图、回执；移除 UI 能力、状态栏布局与视图引用数据 |
| 会话存储与 `Sessions` 能力（`coco-sessions`） | 仍是转录与会话元数据权威源；`Session` 资源是投影，动作调用存储与驱动 |
| 模型目录与配置层（`catalogue`、`provider` 节、`state.yaml`） | 仍是配置权威源；`Model` / `Provider` 资源是投影，动作写配置层并刷新 |
| Profile 注册表与 `core.profile` | 保持不变；`Profile` 资源是投影，`select` 在绑定切换回调的宿主里原地切换（`switch_profile`）并写配置，无切换回调时（终端 CLI）写配置并重启 |
| `CommandsSpec` / `CommandPlugin` | 保持不变；`Command` 资源投影命令并提供 `invoke` |
| `coco-skill`、`coco-auto-review`、`coco-tools` 后台任务 | 分别投影 `Skill`、`StatusItem` / `Notice`、`Task`；领域机制保持不变 |
| 对话事件与账本、流式输出 | 保持现有总线与会话存储；由 UI 自行渲染 |
| UI 本地状态 | 留在 UI 进程或宿主，不进入资源存储 |

## 明确不做

- 不实现完整 Kubernetes API 机器：无 etcd / raft、准入 webhook、RBAC、标签选择器、终结器与软删除、API 聚合。
- 资源定义不携带 `group`、`api_version` 或每类型独立版本号；版本只取发行版版本，类型身份由插件键限定。
- 不引入模板表达式、CEL 或任意求值器；UI 清单的绑定限于路径插值、封闭格式与单字段条件。
- 不提供运行时按功能编写的控件或面板注册；新增界面由各 UI 发行版自己的呈现清单与渲染器完成。
- 资源存储不承载流式 token 增量、正文与思考片段；这些继续走总线事件与会话账本。
- 编辑器、工作区布局、笔记、草稿、键位、状态带布局与视图定义属于 UI 进程或其宿主状态，不进入资源层。
- SQL 迁移只在隔离数据库内执行，不向插件开放核心资源库的任意 DDL 或跨表访问。
- 不提供跨网络多租户 API 服务；资源接口只服务 runtime 端口与本地 IPC。

## 验收

| 检验 | 结果 |
|:---|:---|
| UI 不含按功能硬编码的领域面板 | 审批、会话、模型、profile、变更、任务、用量与状态段均由 UI 清单从普通字段本地投影渲染 |
| YAML 定义规划期校验 | 坏 YAML、未知字段（含呈现类顶层键）、重复全称类型、坏作用域/保留组合、坏动作与坏迁移目录在规划期或注册期失败 |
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
| 字段契约与 UI 独立 | `coco-api` 不导出视图/UI 节点/能力类型；TUI 与 Flet 各自的清单从普通字段本地投影；资源 YAML 与 wire 不含呈现数据 |
| 领域存储权威 | 转录、trace、记忆正文仍写入所属插件存储；资源层不写这些文件 |
| 聚合无专用 kind | 收件箱、Inspector 与状态条由 UI 清单从资源字段本地投影并跨 runtime 聚合 |
| 前端本地状态不落资源 | 草稿、编辑器、工作区、笔记与项目注册表不出现在资源存储中 |
