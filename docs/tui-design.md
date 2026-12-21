Title: coco agent TUI 设计（资源消费前端）
Author(s): gemo
Last updated: 2026-12-21
Status: 已实现

本文描述终端前端 `coco agent` 的实现形态。终端前端是资源层的消费者：对话块来自总线事件，功能表面来自资源定义与投影视图，前端只持有本地交互状态并回发意图。代码是最终权威；资源规格见 `docs/resources-design.md`。

## 定位

开发者在终端里交给编码 agent 一项任务，视线只在三种时刻回到界面：「它在干什么」「它刚才做了什么」「现在需要我决定什么」。

界面由 `coco.agent.tui` 的 Textual 应用 `ChatApp` 承载，并接入共享的 `FrontHost` / `FrontKernel`。它不注册资源定义或控制器，不装运功能专属面板或工具视图代码；审批、模型、会话、profile、命令、任务、改动、用量与状态段都由声明式定义、list-watch 数据与 `project()` 投影驱动。

## 判据

1. **资源是数据，渲染是前端原语。** TUI 只认识 surface 与 component 词汇，不认识业务面板名或工具名。
2. **显示层永不权威。** 模型读到、账本保存、导出携带的始终是原路径的结果文本；`ToolCall`、`Change` 等资源只是显示投影。
3. **语义先于颜色。** 色调 `neutral` / `accent` / `success` / `warning` / `error` / `muted` 与角色 `prompt` / `agent` / `thinking` / `tool` / `notice` / `error` / `change` / `review` / `status` / `approval` 先表达含义，颜色只是宿主映射。
4. **前端本地状态留在前端。** 搜索过滤、选中行、表单草稿、浮层开关、输入历史与未提交文本不进入资源存储。

## 布局

`ChatApp.compose` 自上而下：

| 区域 | 实现 |
|:---|:---|
| 对话区 | `VerticalScroll` 内的 `Static` 块列表，随流式回复就地更新，追加后滚到底部 |
| 表面区 | `#surfaces` 静态区，按当前投影渲染 `bar` / `inline` / `inspector` / `toast` / `inbox` 视图与当前 `overlay` 视图；`status` 视图只在状态带渲染，不在表面区重复出现 |
| 编辑框 | `TextArea`（`#prompt-editor`），随行数增高，超过 8 行内部滚动 |
| 状态带 | 单行 `Static`（`#status`），按 `status.yaml` 布局汇总状态段值 |

浮层（`overlay`）保存在前端状态的 `_overlay` 中，和搜索文本、选中行、表单草稿一起渲染到表面区；它们不改变对话区内容。

## 资源消费与通用渲染

### 启动与数据通道

`ChatUI._start_tui` 从核心取得 `ctx.resource_definitions()` 与 `ctx.list_resources()`，把定义与快照交给 `ChatApp`；`ChatApp` 用 `FrontKernel(TUI_CAPABILITIES)` 接收 `DefinitionFrame` 与 `ResourceSnapshotFrame`，并经 `ctx.watch_resources(handler, since=version)` 订阅增量。`on_resource_event` 在应用线程调用 `kernel.apply_resource_event` 后重绘表面。

`FrontKernel.context(runtime)` 从 `Session.status.model` 与 `Profile.status.current` 推导 `ProjectionContext`；`kernel.views(...)` 调用契约层的确定性 `project()` 产出带 runtime 身份的 `KernelView`，供 TUI 渲染、`ViewRef` 查找与跨 runtime 聚合。

### 落点

| surface | TUI 呈现 |
|:---|:---|
| `bar` | 停靠栏：问题、正文与动作按钮，按钮标注带键位提示 |
| `overlay` | 列表 / 表单浮层：模型、会话、profile、命令选择与动作输入表单 |
| `inline` | 通用记录行：工具调用与文件改动 |
| `toast` | 瞬态通知行 |
| `status` | 状态段：`model`、`ctx`、`tok`、`state` 等 |
| `inspector` | 查看信息区：任务、用量、审批与状态的详情字段 / 节点 |
| `inbox` | 待处理项：审批、运行 / 失败任务、错误态回合与通知 |

### 组件渲染器

`coco.agent.tui_render` 为闭集组件各提供一个通用渲染器，`render_view(view, keys=..., search=...)` 按 `component` 分派：

| 组件 | 渲染行为 |
|:---|:---|
| `list` | Rich `Table`：标题、列、行值；`row.current` 标 `●`；本地 `search` 过滤任一列文本；无匹配时显示标题与 `empty` |
| `form` | 标题、正文、输入字段（必填提示、默认值、密钥掩码）、`submit_action` 的键位提示与校验错误行 |
| `detail` | 标题与分节字段，字段按封闭格式格式化并按 tone 着色 |
| `bar` | 问题、正文与动作按钮；动作提示由 `action_hint` 结合键位表生成 |
| `inline` | 角色与语调、标题、元信息（含格式化时长）、细节、失败态与节点正文 |
| `status` | `label` 与格式化后的 `value`，按 tone 着色 |
| `inspector` | 标题、字段、表格与节点正文 |
| `inbox` | 类别、标题、摘要、细节与动作按钮 |

### 能力协商与节点降级

`TUI_CAPABILITIES` 声明前端 `tui`、支持节点 `text`、`markdown`、`code`、`diff`，`mouse=False`、`modal=True`。投影在 `format: nodes` 或节点列表上经 `adapt_nodes` 协商：

- `UiText`：`plain` 或 `markdown` 文本，按 tone 着色；
- `UiCode`：Rich `Syntax` 语法高亮块；`UiDiff`：diff 语法高亮块；
- `UiImage`：退化为 `alt` 纯文本回退；
- 不支持或未知的值按 `fallback()` / `node_fallback` 降级为纯文本，并保留可用 tone。

投影值按封闭格式渲染：`plain`、`timestamp`、`duration`、`bytes`、`tokens` 等；`duration` 按秒输出 `0.2s` 或 `m:ss`，`tokens` 按 `1.0k` 缩写。视图绑定是 `{spec.path}` / `{status.path}` 路径插值与单路径 `when` 条件，没有模板表达式或求值器。

## 交互与意图

- **动作意图**：行激活、按钮、动作表单提交与 `ViewRef` 回执都经 `FrontKernel.intent_for` / `intent_for_view` 构造 `ResourceIntent(op="action")`，经 `Bridge.resource_intent` 送入核心的统一意图通道；`submit_action`、`submit_action_args` 与 `submit_turn_cancel` 走同一条路。
- **动作表单**：有输入 schema 的动作先打开 `FrontKernel.action_form` 投影的通用 `form`；无输入则直接提交动作。取消回合在存在活动 `Turn` 资源时提交 `Turn.cancel` 动作，否则回退到输入通道取消。
- **回执处理**：`show_intent_reply` 收到 `IntentReply`；失败时把错误留在表单并重渲染，保留草稿；成功时清理表单，`notice` 以通知行呈现，`ViewRef` 经 `resolve_view_ref` 挂载对应视图。
- **名单与翻页**：浮层 `list` 的搜索文本、选中行与过滤由 TUI 本地状态保存；`open_kind_surface` 按 kind 提示打开首个 `overlay` 视图，`open_view_ref` 按引用打开视图。
- **审批**：`Approval` 资源在 `status.decision = pending` 时投影出 `bar` 视图；`y` / `n` / `a` 经键位动作 `approve` / `refuse` / `always` 查找挂起 bar 视图里同 `key` 的动作并提交意图。

## 对话块与流式输出

对话内容继续走总线事件通道：

- 用户块在提交时以 `❯ 文本` 追加，带图时显示 `[N image]`；对话区显示的是本轮输入文本，模型看到的是附件解析后的消息。
- `ASSISTANT_DELTA` 把分片追加到当前实时块，`finish_assistant` 用 `ASSISTANT_FINISHED` 的权威回复定稿或移除空块；`TURN_STARTED` / `TURN_FINISHED` 更新回合状态。
- `ASSISTANT_REASONING` 以暗色文本块显示；`REVIEW` 以警告色追加；`show_notice` 追加通知行。
- 行模式（`coco chat`）不开启 Textual：正文分片直接写 stdout（`--final-only` 只在 `TURN_FINISHED` 写权威回复），工具轨迹、审查与通知写 stderr；行模式提供总是拒绝的 `ApprovalSeat`，没有提示表面时审批被拒绝并作为工具结果返回。

工具行、改动行与用量 / 状态段不经事件直接渲染：loop 投影控制器把 `ToolCall.status`、`Change.spec`、`SessionUsage.status` 与 `Turn.status` 写入资源，TUI 从投影视图渲染；`TOOL_STARTED` / `TOOL_FINISHED` 仍发事件，仅触发通知与重绘。详细工具标题、元信息、折叠体与 `body` 节点由工具呈现提供者经 `ToolDisplay` 交给投影控制器，无呈现提供者的工具使用通用行。状态段只在状态带渲染，`#surfaces` 不再重复渲染 `status` 视图。

## 斜杠命令

| 归属 | 命令 | 路径 |
|:---|:---|:---|
| 前端本地 | `/quit` | 直接关闭桥与应用 |
| 前端浮层 | 裸 `/model`、`/sessions`、`/profile`、`/commands` | 按 kind 打开 `Model`、`Session`、`Profile`、`Command` 资源的 `overlay` 列表视图，选中行动作经意图提交 |
| `Command` 资源 | 参数化或插件命令 | 在 `Command` overlay 视图中按名匹配并提交 `invoke(arguments=...)` 动作；控制器发出 `agent.command.invoke` 事件，前端宿主转成 `/<name> <arguments>` 发给驱动 |
| 驱动内置 | `/reload`、`/new`、`/sessions <id>`、`/compact`、`/profile <name>` 等 | 未命中前端或资源命令时把整行经桥发给驱动 |

`RUNTIME_COMMANDS`（`model`、`profile`、`changes`、`reload`、`new`、`sessions`、`compact`、`quit`）与插件命令由目录投影控制器发布为 `Command` 资源；`ChatApp.commands` 另外列出前端声明条目供命令目录使用。`/export` 等前端或驱动命令走既有文本通道。

## 状态带

状态带默认布局来自 `statusbar.DEFAULTS`（左 `model`、`review`，右 `ctx`、`tok`、`state`）；`<config>/status.yaml` 的 `left` / `right` 列表可覆盖，未知段名启动时报告并忽略，文件缺失或损坏回退默认布局。布局只决定槽位的段名与顺序，不产生值。

状态值全部来自 `status` surface 投影，前端不保留任何本地兜底值：

- `_status_views` 先按 `(kind, label)` 对投影分组；同组多个资源（例如每个 `Model` 都声明 `model` 段）按 `ProjectionContext` 中的当前模型 / profile 选取对应资源，没有匹配时取组末项。
- `_ordered_status` 先按 `status.yaml` 的 `left` / `right` 标签顺序取匹配视图；布局之外的额外 status 视图（如 `core/StatusItem` 徽标与段值）按 `(order, kind, name)` 追加。
- `_paint_status` 对每个选定视图调用 `render_status` 逐段拼接到 `#status`；没有视图的槽位不显示，不使用本地 `review` / `state` / `model` 拼装值，`#surfaces` 也不重复渲染 status 视图。
- `Turn` 提供 `state`、`SessionUsage` 提供 `ctx` / `tok`、`Model` 提供 `model`；扩展插件贡献的 `core/StatusItem` 以 `label`、`value`、`tone`、`slot`、`order` 参与同一投影与排序。

默认布局中的 `review` 是槽位名，`auto-review` 插件发布的 `core/StatusItem` label 为 `auto-review`，二者名称不同：`review` 槽位只在存在同名 status 视图时显示；`auto-review` 条目作为额外 status 视图按 `order`（默认 10）追加到布局段之后，与 Flet 状态带规则一致。

## 键盘与配置

键位来自共享 `keymap.yaml`：根级映射为所有前端共享，`fronts.tui` 覆盖终端前端；未知动作或非法值在启动时报告并忽略，文件缺失使用默认表。

| 键 | 行为 |
|:---|:---|
| `enter` | 提交输入；浮层打开时先由浮层交互处理 |
| `shift+enter` / `ctrl+j` / `alt+enter` | 在编辑框插入换行 |
| `ctrl+c` | 取消进行中的回合；1.5 秒内再按一次退出（键位动作 `cancel_turn`） |
| `y` / `n` / `a` | 审批栏挂起时提交 `allow` / `deny` / `always` 动作 |
| `ctrl+p` / `ctrl+n` | 输入历史上一条 / 下一条 |
| 键位动作 `quit` | 默认不绑键；可在 `keymap.yaml` 绑定 |

动作按钮上的键位提示由 `action_hint(action, keys)` 依据视图动作的 `key` 与当前键位表生成；同一动作在 TUI 与 GUI 的键位可以不同。共享 `keymap.yaml` 的动作词汇也包含 GUI 工作区动作（如 `detail_up`、`toggle_detail`、`paste_image`、`split_toggle` 等），终端前端只处理方法表内对应的动作方法。

## 视觉与降级

色调经 Rich 样式映射：`accent` → cyan、`success` → green、`warning` → yellow、`error` → red、`muted` → dim；`neutral` 使用终端默认前景。颜色只用于状态与角色，正文默认前景；终端不支持颜色时文本与角色词仍承载语义。

降级路径与能力协商一致：终端不渲染图片节点（`UiImage` 退化为 `alt` 文本），未知节点退化为纯文本回退；`NO_COLOR` 下 Rich 输出无色；行模式无表面与颜色依赖。

## 前端边界

| 内容 | 归属 |
|:---|:---|
| 资源定义、控制器、投影、存储、watch、调谐、迁移 | 核心与插件 |
| 对话块、流式正文、思考与审查事件 | 总线事件通道；前端只做块渲染 |
| 工具行、改动行、审批栏、选择器、状态段、收件箱与 Inspector 内容 | 资源投影视图；动作与表单回执走意图 |
| 搜索文本、选中行、浮层开关、表单草稿、输入历史、未提交文本 | TUI 本地状态 |
| `keymap.yaml`、`status.yaml` | 前端配置；只提供布局与键位覆盖 |
| 对话账本、转录导出数据 | 会话存储与后端通道；前端只消费事件与原始文本 |

## 明确不做

TUI 不注册资源定义或控制器；不按功能名硬编码面板、工具视图或审批规则；不实现鼠标交互、右侧常驻面板或模板求值器；不把本地草稿与布局写入资源存储。
