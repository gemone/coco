Title: coco agent TUI 设计（资源消费前端）
Author(s): gemo
Last updated: 2026-12-22
Status: 已实现

本文描述终端前端 `coco agent` 的实现形态。终端前端是资源层的 UI 消费者：对话块来自总线事件；功能表面由 TUI 自己的呈现清单从普通资源字段本地投影，不经过运行时投影；前端只持有本地交互状态并回发意图。代码是最终权威；资源规格见 `docs/resources-design.md`。

## 定位

开发者在终端里交给编码 agent 一项任务，视线只在三种时刻回到界面：「它在干什么」「它刚才做了什么」「现在需要我决定什么」。

界面由 `coco.agent.tui` 的 Textual 应用 `ChatApp` 承载，并接入共享的 `FrontHost` 与 `FrontKernel`。它不注册资源定义或控制器；审批、模型、会话、profile、命令、任务、改动、用量与状态段的呈现都写在 `coco.agent.tui_presentation.TUI_MANIFEST` 里，资源定义本身只含字段与动作。

## 判据

1. **资源只含数据与行为，呈现属于 UI。** TUI 的清单认识落点与组件词汇，不要求运行时发送视图或节点。
2. **显示层永不权威。** 模型读到、账本保存、导出携带的始终是原路径的结果文本；`ToolCall`、`Change` 等资源只是领域数据与状态。
3. **语义先于颜色。** 色调 `neutral` / `accent` / `success` / `warning` / `error` / `muted` 在 TUI 清单中映射，由解析后的主题给出 Rich 样式；无色终端下语义词保持不变。
4. **UI 本地状态留在 UI 进程。** 搜索过滤、选中行、表单草稿、浮层开关、输入历史与未提交文本不进入资源存储或运行时协议。

## 布局

`ChatApp.compose` 自上而下：

| 区域 | 实现 |
|:---|:---|
| 对话区 | `VerticalScroll` 内的 `Static` 块列表，随流式回复就地更新，追加后滚到底部 |
| 表面区 | `#surfaces` 静态区，按清单投影渲染 `bar` / `toast` / `inbox` 视图与当前 `overlay` 视图；`inspector` 平时隐藏，`ctrl+o` 打开或收起；`status` 视图只在状态带渲染；`inline` 事件行进入对话区，不常驻表面区 |
| 编辑框 | 圆角输入行 `#prompt-row`，左侧 `❯` 前缀，内嵌 `TextArea`（`#prompt-editor`），随行数增高，超过 8 行内部滚动 |
| 状态带 | 单行 `Static`（`#status`），按 `status.yaml` 布局汇总状态段值 |

浮层保存在前端状态的 `_overlay` 中，和搜索文本、选中行、表单草稿一起渲染到表面区；它们不改变对话区内容。

## 资源消费与通用渲染

### 启动与数据通道

`ChatUI._start_tui` 从核心取得 `ctx.resource_definitions()` 与 `ctx.list_resources()`，把定义与快照交给 `ChatApp`；`ChatApp` 用 `FrontKernel(TUI_MANIFEST)` 接收 `DefinitionFrame` 与 `ResourceSnapshotFrame`，并经 `ctx.watch_resources(handler, since=version)` 订阅增量。`on_resource_event` 在应用线程调用 `kernel.apply_resource_event` 后重绘表面。

`FrontKernel.context(runtime)` 从驱动经 `set_model` 报告的本次运行所选模型（须对应已投影的 `Model` 资源）、`Session.status.model` 与 `Profile.status.current` 推导 `ProjectionContext`；驱动未报告选择时以 `Session.status.model` 为准，显式报告无选择时模型为空；`kernel.views(...)` 用 TUI 清单在本地投影普通资源字段，产出带 runtime 身份的 `KernelView`。

### 落点

| surface | TUI 呈现 |
|:---|:---|
| `bar` | 停靠栏：问题、正文与动作按钮，按钮标注带键位提示 |
| `overlay` | 列表 / 表单浮层：模型、会话、profile、命令选择与动作输入表单 |
| `inline` | 对话事件流中的通用记录行：工具调用、文件改动与通知；按资源到达顺序追加到对话区，不堆在底部表面区 |
| `toast` | 瞬态通知行 |
| `status` | 状态段：`model`、`ctx`、`tok`、`state` 与扩展状态条目 |
| `inspector` | 按需查看区：`ctrl+o` 展开工具完整输出、任务、用量、审批与变更详情，不常驻占用对话高度 |
| `inbox` | 待处理项：运行 / 失败任务、错误态回合与通知（审批由 `bar` 独占） |

### 组件渲染器

`coco.agent.tui_render` 为闭集组件各提供一个通用渲染器，`render_view(view, keys=..., search=...)` 按 `component` 分派：

| 组件 | 渲染行为 |
|:---|:---|
| `list` | Rich `Table`：标题、列、行值；`row.current` 标 `●`；本地 `search` 过滤任一列文本；无匹配时显示标题与 `empty` |
| `form` | 标题、正文、输入字段（必填提示、默认值、密钥掩码）、`submit_action` 的键位提示与校验错误行 |
| `detail` | 标题与分节字段，字段按封闭格式格式化并按 tone 着色 |
| `bar` | 问题、正文与动作按钮；动作提示由 `action_hint` 结合键位表生成 |
| `inline` | 角色与语调、标题、元信息（含格式化时长）、细节与失败态；正文默认隐藏 |
| `status` | `label` 与格式化后的 `value`，按 tone 着色 |
| `inspector` | 标题、字段与表格 |
| `inbox` | 类别、标题、摘要、细节与动作按钮 |

资源定义中的 `ToolCall.status.body` 是纯文本字符串；`inline` 默认不显示正文（工具输出与 diff 内容不常驻对话区）；`ctrl+o` 打开的 `ToolCall` inspector 使用闭合的 `format`（`plain` / `markdown` / `code` / `diff`）与独立的 `syntax` 绑定（`{status.syntax}`，值为 `diff` 时走 diff 高亮，其余作为代码语言）按需渲染完整 body。投影值按封闭格式渲染：`plain`、`timestamp`、`duration`、`bytes`、`tokens` 等；`duration` 按秒输出 `0.2s` 或 `m:ss`，`tokens` 按 `1.0k` 缩写。UI 侧绑定是 `{spec.path}` / `{status.path}` 路径插值与单路径 `when` 条件，没有模板表达式或求值器。

## 交互与意图

- **动作意图**：行激活、按钮、动作表单提交都经 `FrontKernel.intent_for` / `intent_for_view` 构造 `ResourceIntent(op="action")`，经 `Bridge.resource_intent` 送入核心的统一意图通道；`submit_action`、`submit_action_args` 与 `submit_turn_cancel` 走同一条路。
- **动作表单**：有输入 schema 的动作先打开 `FrontKernel.action_form` 生成的通用表单；无输入则直接提交动作。取消回合在存在活动 `Turn` 资源时提交 `Turn.cancel` 动作，否则回退到输入通道取消。
- **回执处理**：`show_intent_reply` 收到 `IntentReply`；失败时把错误留在表单并重渲染，保留草稿；成功时清理表单，领域结果（如 `CommandResult`）的文本由 TUI 呈现为记录或通知行。
- **名单与翻页**：浮层 `list` 的搜索文本、选中行与过滤由 TUI 本地状态保存；`open_kind_surface` 按 kind 提示打开首个 `overlay` 视图。
- **审批**：`Approval` 资源在 `status.decision = pending` 时由清单投影出 `bar` 视图独占决定与动作提示，不再投影 inbox 卡片；`y` / `n` / `a` 经键位动作 `approve` / `refuse` / `always` 查找挂起 bar 视图里同 `key` 的动作并提交意图。`deny` 动作声明可选的 `note` 输入，`N`（键位动作 `refuse_note`）打开该动作的表单，提交 `deny` 时带上输入的 `note`；`n` 仍直接提交不带参数的 `deny`。循环把非空 `note` 写进工具结果 `(denied by operator: <note>)`，空 `note` 保持 `(denied by operator)`。

## 对话块与流式输出

对话内容继续走总线事件通道：

- 用户块在提交时以 `❯ 文本` 追加，带图时显示 `[N image]`；对话区显示的是本轮输入文本，模型看到的是附件解析后的消息。
- `ASSISTANT_DELTA` 把分片追加到当前实时 Markdown 块，`finish_assistant` 用 `ASSISTANT_FINISHED` 的权威回复定稿或移除空块；`RETRY` 是尝试边界，`restart_assistant` 丢弃被拒绝尝试的实时块并清空实时状态，下一个调用从新块开始；`show_assistant` / 历史加载同样以 Rich Markdown 渲染；`TURN_STARTED` / `TURN_FINISHED` 更新回合状态。
- `ASSISTANT_REASONING` 分片累积到同一个折叠块：默认只显示 `thinking · N chars` 摘要，`ctrl+t` 展开或收起全部思考正文；`REVIEW` 以警告色追加；`show_notice` 追加通知行。
- 行模式（`coco chat`）不开启 Textual：不写正文分片，每次模型调用只在 `ASSISTANT_FINISHED` 写出权威回复（`--final-only` 只在 `TURN_FINISHED` 写权威回复），被丢弃的尝试不落 stdout，工具轨迹、审查与通知写 stderr；行模式提供总是拒绝的 `ApprovalSeat`，没有提示表面时审批被拒绝并作为工具结果返回。

工具行、改动行与用量 / 状态段不经事件直接渲染：loop 投影控制器把 `ToolCall.status`、`Change.spec`、`SessionUsage.status` 与 `Turn.status` 写入资源，TUI 从本地清单投影渲染；`TOOL_STARTED` / `TOOL_FINISHED` 仍发事件，仅触发通知与重绘。`inline` 资源视图在资源首次到达时按时间顺序追加为对话区块，资源状态修改时在原位置替换该块，资源删除或条件失效（如通知已 dismiss）时移除，因此工具与改动事件出现在对话流中而不是从底部冒出。详细工具标题、元信息、纯文本 body 与 syntax 由工具数据提供者经 `ToolDisplay` 交给投影控制器，无提供者的工具使用通用行；inline 只显示标题/元信息/细节，完整 body 默认隐藏并留在 `ctrl+o` 的 inspector 里查看。

## 斜杠命令

| 归属 | 命令 | 路径 |
|:---|:---|:---|
| 前端本地 | `/quit`、`/theme` | `/quit` 直接关闭桥与应用；`/theme` 列出或切换并持久化终端主题 |
| 前端浮层 | 裸 `/model`、`/sessions`、`/profile`、`/commands` | 按 kind 打开 `Model`、`Session`、`Profile`、`Command` 资源的 `overlay` 列表视图，选中行动作经意图提交 |
| `Command` 资源 | 参数化或插件命令 | 在 `Command` overlay 视图中按名匹配并提交 `invoke(arguments=...)` 动作；控制器发出 `agent.command.invoke` 事件，前端宿主转成 `/<name> <arguments>` 发给驱动 |
| 驱动内置 | `/reload`、`/new`、`/sessions <id>`、`/compact`、`/profile <name>` 等 | 未命中前端或资源命令时把整行经桥发给驱动 |

`RUNTIME_COMMANDS`（`model`、`profile`、`changes`、`reload`、`new`、`sessions`、`compact`、`quit`）与插件命令由目录投影控制器发布为 `Command` 资源；`ChatApp.commands` 另外列出前端声明条目供命令目录使用。

## 状态带

状态带默认布局来自 `statusbar.DEFAULTS`（左 `model`、`review`，右 `ctx`、`tok`、`state`）；`<config>/status.yaml` 的 `left` / `right` 列表可覆盖，未知段名启动时报告并忽略，文件缺失或损坏回退默认布局。布局只决定槽位的段名与顺序，不产生值。

状态值全部来自 TUI 清单对 `status` 视图的本地投影：

- `_status_views` 先按 `(kind, label)` 对投影分组；同组多个资源按 `ProjectionContext` 中的当前模型 / profile 选取对应资源，未匹配时非 `Model` 组回退到最后一个，`Model` 组不输出（未选中的已配置模型不显示为当前）。
- `_ordered_status` 先按 `status.yaml` 的标签顺序取匹配视图；额外 status 视图按清单定义的 `order` 追加。
- `_paint_status` 对每个选定视图调用 `render_status` 逐段拼接到 `#status`；没有视图的槽位不显示。
- `Turn` 提供 `state`、`SessionUsage` 提供 `ctx` / `tok`、`Model` 提供 `model`；扩展插件贡献的 `core/StatusItem` 字段为 `id / value / active`，由 TUI 清单映射成状态带显示与顺序。

## 键盘与配置

键位来自共享 `keymap.yaml`：根级映射为所有前端共享，`fronts.tui` 覆盖终端前端；未知动作或非法值在启动时报告并忽略，文件缺失使用默认表。

| 键 | 行为 |
|:---|:---|
| `enter` | 提交输入；浮层打开时先由浮层交互处理 |
| `shift+enter` / `ctrl+j` / `alt+enter` | 在编辑框插入换行 |
| `ctrl+c` | 取消进行中的回合；1.5 秒内再按一次退出（键位动作 `cancel_turn`） |
| `ctrl+o` | 打开或收起 `inspector` 详情表面（键位动作 `open_detail`） |
| `ctrl+t` | 展开或收起思考块正文（键位动作 `toggle_detail`） |
| `escape` | 关闭当前 overlay 列表或表单（键位动作 `close_commands`） |
| `y` / `n` / `a` | 审批栏挂起时提交 `allow` / `deny` / `always` 动作 |
| `N` | 审批栏挂起时打开 `deny` 动作的表单，填写备注后提交带 `note` 的 `deny`（键位动作 `refuse_note`） |
| `ctrl+p` / `ctrl+n` | 输入历史上一条 / 下一条 |
| 键位动作 `quit` | 默认不绑键；可在 `keymap.yaml` 绑定 |

动作按钮上的键位提示由 `action_hint(action, keys)` 依据清单动作的 `key` 与当前键位表生成。

## 视觉与降级

颜色全部来自解析后的主题 `coco.agent.tui_theme.Theme`：六个语义色调（`neutral`、`accent`、`success`、`warning`、`error`、`muted`）、Textual 应用调色板（`surface` / `panel` / `primary` / `accent` / `text-muted`）与语法高亮主题名（`code` / `diff` 正文）。`tui_render` 与 `tui` 中的标题、标签、提示、错误、思考与通知样式都经该主题取色，没有任何写死的颜色名或固定语法主题。

- **内置主题**：`dark`（原有配色：`accent` cyan、`success` green、`warning` yellow、`error` red、`muted` dim，`neutral` 用终端默认前景）与 `light`（浅底配色）。默认记忆值是 `system`；`system` 跟随 Textual 的明暗信号解析：`TEXTUAL_THEME` 指向的内置主题的明暗，其次是终端 `COLORFGBG` 背景字段，缺省按深色处理。
- **选择与持久化**：选择写在 `state.yaml` 的 `chat.theme`（与 `chat.model` 同文件，现有锁保护）。`coco agent --theme <name>` 只对本次运行生效，不写入状态；未知名称在启动前报错退出。
- **命令**：`/theme` 报告当前主题与可用名称；`/theme <name>` 切换并持久化，未知名称报错且当前主题保持不变。切换即时重绘转写、表面区、状态带、提示前缀、代码与 diff 高亮以及 Textual 应用主题。
- **自定义主题**：`<config home>/themes/*.yaml`，文件名为主题名。内容为 `tones: {neutral, accent, success, warning, error, muted}`（Rich 样式串，除 `neutral` 外必须带颜色）、`syntax: <Pygments 样式名或 ansi_dark/ansi_light>` 与可选 `surface: <颜色>`；`syntax` 的明暗底色决定派生调色板。加载时校验，非法或损坏的文件报告一次并忽略，不阻止前端启动。仅读取配置主目录下的主题文件，不读取项目目录。
- **无颜色降级**：`NO_COLOR` 非空或控制台无颜色（`TERM=dumb` / `unknown` 或无色系统）时解析为无色主题：不输出颜色样式，但角色词与标签（`error`、工具名、字段名等）照常保留。
- 颜色只用于状态与角色，正文默认前景；正文格式按清单选择：plain 文本、markdown 文本、diff 高亮或代码语言高亮；终端不支持的富形状由 TUI 自己按定义降级。

## 前端边界

| 内容 | 归属 |
|:---|:---|
| 资源定义、控制器、存储、watch、调谐、迁移 | 核心与插件 |
| 视图清单、格式、标签、色调、键位、状态带组合 | TUI 发行版（`tui_presentation.py`、`tui_render.py`） |
| 对话块、流式正文、思考与审查事件 | 总线事件通道；TUI 只做块渲染 |
| 工具行、改动行、审批栏、选择器、状态段、收件箱与 Inspector 内容 | TUI 清单从普通资源字段本地投影；动作与表单回执走意图 |
| 搜索文本、选中行、浮层开关、表单草稿、输入历史、未提交文本 | TUI 本地状态 |
| `keymap.yaml`、`status.yaml` | UI 配置；只提供布局与键位覆盖 |
| `chat.theme`、`--theme`、`<config home>/themes/*.yaml` | 终端前端本地主题状态与主题文件；其余前端不读 |
| 对话账本、转录导出数据 | 会话存储与后端通道；TUI 只消费事件与原始文本 |

## 明确不做

TUI 不注册资源定义或控制器；不要求运行时发送视图、节点树或能力描述；不按功能名硬编码业务面板；不实现鼠标交互、右侧常驻面板或模板求值器；不把本地草稿与布局写入资源存储。
