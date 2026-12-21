Title: coco agent GUI 设计（Flet 会话工作台）
Author(s): gemo
Last updated: 2026-12-21
Status: 已实现

本文描述当前代码的 Flet 会话工作台形态与共享运行时契约。终端前端见 `docs/tui-design.md`；装配与运行时端口见 `docs/architecture.md`；资源层规格见 `docs/resources-design.md`。代码是最终权威。

## 1. 定位

GUI 收敛为单一会话工作区，打开后直接进入当前会话的工作台。会话通过顶部标签条切换，每个对话拥有独立的运行时、转写、草稿、模型选择与任务状态；打开的文件以代码面板标签呈现，聊天工作台保持可见。左侧边栏承载 `会话 / 文件 / 笔记` 视图与项目/会话树（收件箱仅保留顶栏入口）；项目与会话也可通过顶栏搜索和 `Ctrl+K` 命令面板切换，添加项目由侧栏、更多菜单或 `Ctrl+Shift+N` 提供。旧版驾驶舱总览已移除。

右侧上下文栏在 Inspector 与收件箱之间切换：默认显示 Inspector，点击顶栏 `收件箱` 按钮改为显示待处理项列表。Flet GUI 是资源消费者：定义帧、list-watch 数据与视图投影来自运行时，审批、任务、模型、用量、改动与通知都由资源视图驱动；前端只做通用渲染、跨 runtime 聚合与意图路由。项目注册表、工作区布局、编辑器缓冲区、笔记与草稿保留在 GUI 前端或宿主状态。原生窗口标题栏隐藏，应用栏承担侧栏开关与关闭窗口动作。

## 2. 外壳与断点

| 区域 | 桌面宽屏尺寸 | 职责 |
|:---|:---|:---|
| 应用栏 | 高 40 | 侧栏开关、coco 标记、面包屑、全局搜索与命令、模型选择、新建、收件箱、更多菜单、关闭窗口 |
| 左侧栏 | 宽 248 | 会话/文件/笔记模式切换、项目列表、项目内会话树、添加项目、更多入口 |
| 会话标签条 | 高 30 | 活跃会话、运行/审批字形、关闭标签、新建标签 |
| 工作台 | 自适应 | 会话头、转写列、输入坞、审批条、补全与附件 |
| 代码面板 | 自适应 | 文件标签条与编辑器，与工作台并排或单栏切换 |
| 右侧上下文栏 | 宽 340 | 跨 runtime 聚合的 Inspector，或收件箱列表与详情 |
| 状态条 | 高 26 | 各 runtime 的状态 surface 段、项目、待决定计数与键位提示（打开文件时为文件路径与修改状态） |

断点：

| 宽度 | 左侧栏 | 右侧上下文栏 | 中央工作台 |
|:---|:---|:---|:---|
| ≥ 1280 | 常驻 248，可折叠 | 常驻 340 | 转写与输入坞按中央区宽度动态填充；打开文件时工作台与代码面板并排 |
| 1000–1279 | 常驻 224，可折叠 | 默认收起，按 `Ctrl+G` 或收件箱展开 | 侧栏或右栏展开/收起时立即重新填充；中央区足够宽时工作台与代码面板并排 |
| < 1000 | 默认收起，按 `Ctrl+B` 展开 | 默认收起，按需展开 | 单栏显示当前聚焦面板，顶部 `会话 / 代码` 切换条在两者间切换 |

最小目标窗口 `960×640`。断点切换只重排外壳，不重建运行时与草稿状态；侧栏与右栏状态通过应用栏按钮、`Ctrl+B`、`Ctrl+G` 切换。

## 3. 顶栏与导航

应用栏从左到右：

- 侧栏开关图标按钮（`Ctrl+B`）。
- `coco` 标记与分隔线。
- 面包屑：`项目名 › 会话标题`；没有打开会话时为 `未打开会话`。
- 搜索框：显示 `搜索项目、会话、命令…` 与 `Ctrl K`，点击或按 `Ctrl+K` 打开命令面板。
- `+ 新建`：新建会话运行时标签。
- `收件箱 N`：切换右侧收件箱上下文；打开时按钮使用强调态，右栏左边界同步使用强调色。
- `⋯` 更多菜单：`模型设置`、`add project`、`profiles`、`导出对话`、`reload config`、`toggle theme`、`语言：English`、`quit`。菜单是锚定的下拉弹出菜单（`PopupMenuButton`），不是模态对话框；侧栏底部「更多」复用同一组菜单项。`profiles` 打开当前运行时的 `Profile` 资源 `overlay` 列表视图。
- 关闭窗口按钮：隐藏原生标题栏后的窗口关闭入口。

模型选择使用输入卡内的内联选择面板：点击输入区工具栏的模型选择器、更多菜单的「模型设置」或输入 `/model` 打开当前会话的 `Model` 资源 `overlay` 列表视图，菜单完全收在输入卡边界内；当前项由投影上下文（`Session.status.model`）标记， `add model` / `add provider` 的动作输入 schema 投影为模态表单。左侧边栏不再放模型设置入口；顶栏和会话头不再放置模型选择芯片，当前模型在已选中的选择器与状态条中体现。

左侧栏顶部为 `会话 / 文件 / 笔记` 模式切换（收件箱入口只在顶栏提供）。`会话` 模式展示项目树：每个项目行显示折叠箭头、状态色点、项目名、待处理/会话计数和新建会话按钮；展开后列出该项目下的会话，每行显示状态字形、标题与等待/耗时/失败标记，活跃行使用强调色底纹与左侧色条。`文件` 模式展示当前项目文件树（忽略构建缓存与依赖目录），支持新建文件、新建文件夹、重命名、删除空目录与删除文件；当前打开文件在树中高亮，点击文件在代码面板打开或激活文件标签。 `笔记` 模式展示跨文件的全部笔记，按文件分组并显示行号、选中代码预览与笔记内容；支持逐条勾选、全选/取消全选、删除所选、清空、发送所选与发送全部（多会话时选择目标会话，发送只填入输入框草稿），点击笔记会打开对应文件并选中原注解范围；笔记保存在共享的跨文件存储中，文件切换、关闭或主题重建不会丢失，并持久化到状态文件。侧栏底部提供 `添加项目` 与 `更多`。侧栏与中央区、中央区与右侧上下文栏之间各有可拖动的分隔条，拖动可调整侧栏（180–420px）与上下文栏（240–520px）宽度并立即重排布局；停靠到顶部/底部时由水平分隔条调整高度（120px 至窗口可用高度的上限）并立即重排。面板标题行的 `⋮⋮` 拖动柄可拖到另一面板上交换停靠侧，也可拖到工作区四边（边缘 25% 热区，悬停高亮对应边框）停靠到左/右/上/下四边；工作区中央区域是禁用的停靠落点，不显示高亮也不接受放置。

会话标签条只承载会话标签；打开文件后在右侧代码面板新增或激活文件标签，聊天会话不会被替换。同一路径只保留一个文件标签，重复打开时激活已有标签；关闭最后一个文件标签后代码面板收起。文件标签显示文件名与未保存标记，关闭标签只关闭编辑视图。编辑器头部提供 Markdown 预览/编辑切换（`.md`/`.markdown` 文件默认渲染预览，可切回源码编辑）、`Diff`、`还原`、`保存` 与关闭按钮，并显示 LSP 状态与诊断计数；编辑器使用自研 Flutter 扩展 `coco_editor`（`coco-flet-editor` 包的 `flutter/coco_editor`，单个 Flutter `TextField`）提供单一可编辑等宽视图：按文件扩展名映射 highlight.js 语言，提供语法高亮、行号、自动换行与选区同步；选中非空文本后在选区下方显示轻量提示「添加笔记 · Ctrl+Alt+N」，点击提示、右上角「笔记」按钮、右键「添加笔记」或按 `Ctrl+Alt+N` 才展开选区下方的就地笔记输入卡片，不弹模态对话框；保存后笔记以卡片锚定在原选区末行下方显示；底部列表只保留逐条勾选、全选/取消全选、删除所选、清空、发送所选与发送全部等批量管理，多个笔记按段落合并；发送动作只把格式化文本填入目标会话的输入框草稿，不直接提交回合，多会话时通过批量发送的锚定会话菜单选择目标；输入、换行、还原时高亮与行号即时更新；自建客户端由 `flet build linux` 编译扩展，`coco gui` 在仓库根目录启动时使用 `build/linux` 下的客户端；Diff 视图展示相对打开时基线的 unified diff；只有已注册项目目录内的 UTF-8 文本文件可打开和保存，二进制文件与目录外路径给出错误提示并禁用编辑。保存或编辑时同步文档到可选 LSP 客户端（Python: pyright、TypeScript: typescript-language-server、Rust: rust-analyzer、C/C++: clangd），`textDocument/publishDiagnostics` 诊断同时显示在编辑器底部列表和编辑器 gutter 的 `Issue` 标记（错误/警告/信息）；`gui.yaml` 的 `lsp: false` 可关闭 LSP。

会话标签条末尾的拆分按钮在至少有两个可见会话时把第二个会话标签拆到右侧新面板；再次点击会把该标签移回会话面板并折叠空面板。会话分屏与文件代码面板彼此独立：会话标签切换只改变会话面板内容，不关闭代码面板。

工作区由可递归拆分的面板树组成，面板内会话与文件标签都可拖动：

- 同一标签条内拖到另一个标签上调整顺序；拖到标签条空白处移到末尾。
- 拖到另一面板的标签条或内容区会移动标签并激活；跨面板移动后源面板为空时自动折叠。
- 拖到目标面板左、右、上、下边缘（边缘 25% 热区，拖动时高亮对应边）会按方向拆分目标面板并把标签放入新面板。
- 每个面板标签条末尾的 `⋮⋮` 拖动柄可拖动整块面板：落到另一面板中心合并标签，落到边缘按方向拆分为同级或嵌套面板。
- 所有水平/垂直分隔条可拖动调整相邻面板比例，比例夹在 12%–88% 之间；拖动时直接更新子面板扩张值，释放后重新按新宽度布局内部内容。
- 窄屏单面板模式下通过顶部面板切换条选择会话/代码/其他面板，拖拽落点仍在状态模型中保留。

命令面板按名称与摘要过滤命令、已知项目和活跃会话。项目行打开或创建该项目的会话标签；会话行定位到已有标签。`add project` 打开目录输入对话框，支持手填路径或通过内嵌目录浏览器逐级进入子目录（无需系统文件选择器）；对话框按钮统一紧凑对齐，取消/添加位于右下。

侧栏内容也可拖入工作区：

- 文件树条目（`文件` 模式）是工作区拖动源，可拖到任一面板中心打开/激活文件标签、拖到面板左/右/上/下边缘拆出新面板打开文件；已有文件标签会移动到目标面板而不重复创建。
- 文件树条目拖到聊天输入框时，图片文件按 `@<绝对路径>` 形式插入附件引用，其他文本文件插入项目相对路径（含空格时自动引用），输入框在文件悬停期间使用强调边框反馈；非文件拖拽不会高亮输入框，审批锁定状态下不接受放置。
- 会话树条目是工作区拖动源，可拖到任一面板中心打开或激活会话标签、拖到面板边缘拆分出新会话面板；已隐藏的会话可重新拖入面板恢复显示并成为活跃会话。
- 所有拖动源带短标签浮层反馈；文件树、会话树与面板拖动柄使用 Flet `Draggable`/`DragTarget` 的工作区与停靠组，互不吞并对方事件。

## 4. 会话标签

```text
[ 修复 parser 边界条件  ● × ] [ tests-refactor  ⚠ × ] [ + ]
```

- 标签显示状态字形、标题、待审批警告与关闭按钮；无标题的新会话显示 `新会话 N`。
- 点击标签切换当前运行时；标签可拖动排序、拖到另一面板或拖到面板边缘拆分；`+ 新建`、顶栏 `+ 新建`、`Ctrl+N`、工作台输入的 `/new` 与 `/sessions new` 创建或聚焦会话标签。`Session` 资源 overlay 的行选择与 kind 级 `new` 动作只发送 `ResourceIntent`：运行时 `SessionController` 发出 `sessions.open` / `sessions.new` 总线事件，由共享 `FrontHost` 转成 `/sessions <id>` 行交驱动，GUI 不在本地直接打开或聚焦会话标签。
- 新建会话打开新的运行时标签，当前会话保持运行与草稿；关闭标签只从视图分离，不终止后台运行时。
- 关闭最后一个标签后工作区显示空态与 `+ 新建会话` 入口；右侧上下文栏收起。

## 5. 工作台

### 5.1 布局

- 会话头高 38，左右内边距随宽度取 10 或 16：状态胶囊（状态字形、运行状态与耗时）与工作目录路径（宽度足够时）；会话头不显示审查徽标。
- 转写区左右内边距 20、顶部 14、底部 10；块间距 10；转写块与输入坞随中央工作区宽度动态填充，不绑定固定最大宽。侧栏或右侧上下文栏收起、展开时，中央区自动伸展并重新排布，不重建运行时或草稿。
- 输入坞左右 `16px`、上下 `8px`；上方依次为附件条、审批条、补全浮层、输入卡、元信息行。
- 输入卡圆角 6、边线 1px，聚焦时使用强调色边线，内边距左 10、右 5、上下 5；发送按钮运行中变为停止。
- 输入工具栏：`+` 打开应用内图片选择对话框（路径输入与项目图片列表，不依赖系统文件对话框）；盾牌打开右侧收件箱的「待决定」筛选；模型选择器以内联 `overlay` 视图展开；圆环以 tooltip 显示上下文用量（占用比例、当前上下文与累计输入/输出），悬停或点击直接弹出 tip，不打开侧边栏，`Ctrl+U` 以 toast 显示同一提示；发送按钮提交或停止；不放置未接入的语音占位图标。
- Linux 输入法：启动 `coco gui` 前探测 fcitx5/fcitx 进程；检测到可用且未显式设置时，为 `GTK_IM_MODULE`、`QT_IM_MODULE`、`XMODIFIERS`、`SDL_IM_MODULE` 填入 fcitx 默认值，已设置的 ibus 等用户配置保持不变；缺少 `DBUS_SESSION_BUS_ADDRESS` 或被设为 `disabled:` 时改为 `unix:path=$XDG_RUNTIME_DIR/bus`，保证 GTK fcitx 模块能连到 fcitx5。
- 空态操作徽标可点击：`/ 命令` 与 `@ 文件` 插入对应补全触发符并聚焦输入框，`Ctrl+K 搜索` 打开命令与搜索面板。
- 元信息行左右分布：左侧为宿主主机名、项目名与当前 git 分支（随宽度逐级显示），右侧为 `Enter 发送 · Shift+Enter 换行 · / 命令 · @ 文件`。auto-review 只经 `core/StatusItem` 的 `status` surface 视图进入状态条。

### 5.2 转录块

保留用户 `❯`、助手 Markdown、思考折叠行、错误与通知块。工具行与改动行由 `controller.inline_views(runtime)` 从 `inline` surface 的投影视图取得，经 `coco.flet.resource_views.render_inline` 通用渲染并插入转写列；节点按 `GUI_CAPABILITIES` 协商（`text / markdown / code / diff / image`），不支持节点降级为纯文本回退。Markdown 使用按当前主题令牌生成的样式表（正文、标题、列表、引用、内联代码与代码块圆角背景）以及随主题切换的代码高亮主题，代码块与面板表面颜色一致。`Notice` 资源声明 `placement: inline` 时作为记录渲染，`placement: toast` 时由 `controller.consume_toasts` 消费并显示为底部浮动 toast（SnackBar），不写入会话转写；模态对话框用于 overlay 的 `form` / `detail` / `info` 视图、删除确认、命令面板与文本查看，`list` 视图作为输入卡内联菜单呈现。文本流式输出保留强调色游标，增量 chunk 直接更新已挂载块，整树重建最多每秒一次且侧栏控制树在签名不变时保持缓存挂载，避免流式期间按钮失效或界面卡死。运行时线程的 `FletRuntimeView` 调用进入线程安全 outbox，相邻的流式 chunk 合并后由 UI 线程一次排空；`FrontController` 对纯流式 `FrontEvent` 只记录事件日志、不触发全量界面刷新。侧栏、上下文面板、标签条与转写列按内容签名或控件实例缓存，重绘时保持同一批可滚动控件挂载，避免滚动条反复重挂闪烁与滚动位置丢失。用户正文 13.5px，代码与路径使用等宽字体。

### 5.3 审批态

当前会话存在 `Approval` 资源且 `status.decision = pending` 时，其 `bar` surface 视图在输入区上方投影为审批条，输入框保留草稿但禁用。审批动作使用 `y` / `n` / `a` 或审批条按钮，按视图动作的 `key` 与键位表匹配后经 `ResourceIntent(op="action")` 路由到该运行时的资源通道；输入解锁与审批条 / 收件箱项消失以 `Approval` 资源事件为准。其他会话的审批不锁定当前会话输入，但其 `Approval` 的 `inspector` 视图仍进入跨 runtime 聚合的 Inspector，待处理项进入收件箱的 `待决定` 过滤。

### 5.4 浮层、动作表单与补全

功能选择器由资源定义驱动：`Model`、`Session`、`Profile`、`Command` 各声明 `overlay` 的 `list` 视图，`list` 组件在输入卡内渲染为内联菜单（不打开模态对话框），`form` / `detail` 按通用对话框或视图表面渲染。`add model`、`add provider` 等动作的输入 schema 由 `FrontKernel.action_form` 投影为通用 `form` 视图，字段词汇沿用闭集（文本、枚举、必填、密钥掩码等）。模型列表列出当前目录中的模型并标记当前项；`Session` 列表列出已保存会话，其行选择与 kind 级 `new` 动作只提交意图，由运行时控制器事件驱动 `/sessions <id>` 发给驱动；profile 列表的 `select` 动作发出 `agent.profile.selected` 事件并由前端宿主转成 `/profile <name>`。

`FrontController.trigger_action` 在动作有输入时打开通用表单，否则直接经 `submit_intent` 发送 `ResourceIntent`；`_apply_intent_reply` 把拒绝文本留在表单并保留草稿，成功时关闭浮层、把 `notice` 显示为 toast，并把 `ViewRef` 交给 `open_view_ref` 打开下一视图。补全浮层仍为前端本地状态，由 `keymap.yaml` 与 `status.yaml` 的共享配置读取。

## 6. 模型选择与对话

模型选择以会话为单位：

- 会话记录保存该对话的 `model`；切换会话时驱动恢复该模型的解析结果并通知前端。
- 新会话继承当前选择；导入的旧会话没有模型时回退平台记住的默认选择。
- 输入 `/model` 或从模型列表选择会通过 `Model` 资源的 `select` 动作更新当前会话记录与全局默认；`--model` 不写全局默认，运行中的选择随之保存在当前会话记录。
- 模型选择以输入卡内联列表呈现：从输入区选择器、更多菜单或 `/model` 打开当前对话的 `Model` overlay 视图，当前项由投影上下文标记；需要表单的「添加模型 / 添加 provider」仍以动作表单呈现。
- 会话与 profile 选择同样经 `Session` / `Profile` 的 overlay 动作发出意图，控制器发出驱动事件，前端宿主把它转成 `/sessions <id>` / `/profile <name>` 文本；会话资源与 profile 资源是会话存储和 profile 注册表的投影。GUI 不在本地直接打开或聚焦会话标签。

## 7. 右侧上下文栏

### 7.1 Inspector

工作台默认右栏显示 Inspector，它是资源 `inspector` surface 的跨 runtime 聚合视图：

- 头部：标题、当前会话与项目、`LIVE` / `快照` 标记、关闭按钮。
- 内容按投影的 `kind` 与 runtime 分组（当前 runtime 优先，组标题带项目、runtime 与 kind 名），每组用 `render_view` 渲染对应 `inspector` 视图；没有固定页签，也不按功能名硬编码栏目。
- 当前定义声明 inspector 视图的资源包括：`Approval`（审批详情与节点预览）、`Task`（运行 / 退出状态与日志尾部）、`Change`（改动路径、增删计数与 diff 节点）、`SessionUsage`（上下文与累计用量）、`UsageRecord`（单次调用详情）、`StatusItem`（状态条目详情）等；声明相应视图的插件资源同样进入聚合。
- Inspector 不设独立的「需要决定」区；待处理审批经 `Approval` 的 `inspector` 视图与收件箱的 `decision` 过滤呈现。
- 同一资源在 TUI、GUI 与进程外前端使用同一 `project()` 与同一 `ProjectionContext` 投影，结果一致。

### 7.2 收件箱

点击顶栏 `收件箱 N` 后右栏切为收件箱，再次点击恢复 Inspector：

- 头部显示 `◎ 收件箱` 与待处理总数，使用强调色底纹与边线。
- 列表与计数来自 `kernel.aggregate("inbox")`：聚合各 runtime 中声明 `inbox` surface 视图的资源（`Approval`、`Task`、错误态 `Turn`、`Notice` 等），身份带 runtime 前缀；筛选标签 `全部`、`待决定`、`完成`、`失败` 对应视图数据的 `category`（`decision` / `done` / `failed`），进入收件箱时重置为 `全部`。
- 列表项展示类别、来源（项目 / runtime）、摘要与动作按钮；详情子页用 `render_inbox(..., detail=True)` 渲染投影的完整预览与动作，并附「在会话中打开 ↗」入口。动作点击经 `trigger_action` 提交 `ResourceIntent`；待决定项支持 `允许`、`拒绝`、`始终` 动作，资源更新后对应 bar 与收件箱项消失。打开会话时退出收件箱模式并回到工作台 Inspector。

## 8. 视觉语言与间距

默认主题为暗色，令牌如下；亮色使用对应浅色表面与强调色。

| 令牌 | 深色值 | 用途 |
|:---|:---|:---|
| `bg.base` | `#101216` | 应用底、应用栏、状态条 |
| `bg.pane` | `#14171C` | 工作台窗格、输入区底 |
| `bg.raised` | `#1A1E25` | 卡片、对话框、输入卡 |
| `bg.subtle` | `#1E232B` | 选中项、代码块、芯片 |
| `line.subtle` | `#262C36` | 分隔线、行边界 |
| `line.strong` | `#3A4250` | 输入框、浮层边 |
| `text.primary` | `#E7EAF0` | 正文、标题 |
| `text.secondary` | `#A0A9B7` | 元信息、摘要 |
| `text.tertiary` | `#707A89` | 占位、时间、禁用 |
| `accent` | `#74A8FF` | 焦点、当前标签、用户槽、主按钮 |
| `ok` | `#4BC38C` | 成功工具、运行中、增加行 |
| `warn` | `#E3B341` | 待审批、警告 |
| `error` | `#F07178` | 失败、拒绝、删除行 |

- Flet 的 `ColorScheme` 从同一套令牌生成，对话框、输入框、按钮、弹出菜单（`PopupMenuTheme`）、滚动条与壳层共享配色。对话框为抬升表面、无阴影、圆角 10、1px 边线；弹出菜单使用 `bg.raised` 背景、无阴影、圆角 10。
- 对话框按当前工作区弹性定宽定高：`inset_padding` 为可见侧栏和右侧上下文栏留出空间，内容宽度限制在中央工作区内，高度超过窗口时通过 `scrollable` 与内部滚动收缩；窗口缩放或侧栏展开/收起时，已打开的对话框会同步更新内边距、内容宽高、表单内宽与面板列表高度；对话框始终位于页面遮罩之上，不会被收件箱或 Inspector 覆盖。
- 顶栏、工具条、收件箱与 Inspector 的动作使用紧凑扁平按钮与 24px 图标按钮；选中态使用强调色 tint。
- 应用栏高 40、会话标签条高 30、会话头高 34、状态条高 26；输入框、芯片与按钮圆角 6。
- 应用栏内边距左 12、右 10；状态条左 12、右 10；右侧上下文栏内侧留白左 12、右 12、上 10、下 12。

## 9. 运行时与共享契约

- `coco.api.assembly`、`coco.api.front`、`coco.api.tasks` 与 `coco.api.resources` 定义装配请求、运行时端口（含资源通道 `resources` / `resource_definitions()` / `list_resources()` / `watch_resources()` / `apply_resource_intent()`）、资源通道帧（`DefinitionFrame`、`ResourceSnapshotFrame`、`ResourceEventFrame`、`IntentFrame`、`IntentReplyFrame`、`ViewRefFrame` 与 `FrontSnapshot.definitions`）、资源契约与结构化任务；`coco.core.plan.plan(request)` 统一内部组装与外部来源。
- `LocalRuntimeHost` 在同进程按装配创建运行时，每个运行时拥有独立线程、根目录、任务表与事件总线；`ProcessRuntimeHost` 通过 `python -m coco.agent.runtime.daemon` 的换行分隔 JSON stdio 帧连接进程外运行时，并在 wire 层编解码定义、资源快照、资源事件、意图与 `ViewRef`。
- 两者都经 `RuntimeFrontHost` 把语义 `RuntimeView` 调用转给 Flet 的每运行时 `FletRuntimeView`；运行时线程到 UI 线程的调用先进入每视图 outbox，合并连续流式 chunk 后经共享 `Dispatcher` 排到 UI 线程。UI 线程只负责控件修改与补丁发送，重计算与会话驱动留在运行时线程（或 `--runtime process` 的守护进程）。
- `FletUI` 继承共享 `FrontHost`，只提供 `ResourceFront` 标记；`FrontController` 持有共享 `FrontKernel(GUI_CAPABILITIES)`，从 `FrontSnapshot.definitions` 取定义、用 `port.list_resources()` 取初始快照；资源增量来自 `port.subscribe` 收到的 `FrontEvent.resource`（本地运行时由 `RuntimeFrontHost` 的 `ctx.watch_resources` 转发，进程运行时来自 wire 帧），送入 kernel；`sync_resources` 周期用 `port.list_resources()` 做 list diff 补充缓存。`FrontController` 本身不调用 `resource_definitions()` 或 `watch_resources()`。资源投影、`ViewRef` 解析、动作表单、`action_hint` 与节点降级复用 `coco.agent.front_kernel` 与 `coco.api.resources.project`；`render.py` 声明 `GUI_CAPABILITIES`（节点 `text / markdown / code / diff / image`，`mouse` / `modal` 为真）。
- `coco.flet.resource_views` 为闭集 surface / component 提供通用 Flet 渲染器；`workbench.py` 用 `inline_views` 渲染转写内联行并用 `bar_views` 渲染审批条，`status.py` 按 `status.yaml` 排序 status surface 视图并合并工作区状态，`inbox.py` 聚合 `inbox` surface 与按 kind 分组的 `inspector` surface，`controller.consume_toasts` 消费 toast surface 视图。Inspector、收件箱与状态条跨 runtime 聚合，身份带 runtime 前缀。
- `coco-sessions` 保存可选的 `project` / `cwd` / `model` 元数据并投影 `Session` 资源；`coco-tools` 提供按装配隔离的 `BackgroundTasks` 与任务事件并投影 `Task` 资源；`coco-agent` 投影 `Turn`、`Approval`、`ToolCall`、`Change`、`SessionUsage`、`UsageRecord`、`Model`、`Provider`、`Profile`、`Command`；`coco-skill` 投影 `Skill`；扩展插件按需发布 `core/StatusItem`（auto-review、work-guard、auto-learning、monitor、instruction）与 `core/Notice`（auto-review、auto-learning、monitor）；`coco.flet.projects.ProjectRegistry` 提供 GUI 项目注册表并持久化在 `state.yaml` 的 `gui.projects`。
- `FrontController` 管理项目注册表、运行时端口、可见标签、收件箱与 Inspector 状态、动作意图路由与资源视图缓存；`RuntimeViewState` 保存每个运行时的转写块、草稿、附件、本地浮层、表单草稿与 workbench 局部视图状态。资源数据不进入这些本地状态，本地状态也不进入资源存储或意图。

## 10. 键盘

| 动作 | 键位 |
|:---|:---|
| 命令面板 / 搜索 | `Ctrl+K` |
| 新建会话 | `Ctrl+N` |
| 新建项目 | `Ctrl+Shift+N` |
| 切换侧栏 | `Ctrl+B` |
| 关闭当前标签 | `Ctrl+W` |
| 当前面板下一个 / 上一个标签 | `Ctrl+Tab` / `Ctrl+Shift+Tab` |
| 聚焦下一个 / 上一个工作区面板 | `Ctrl+Alt+→` / `Ctrl+Alt+←` |
| 拆分 / 取消拆分当前会话 | `Ctrl+Shift+S` |
| 聚焦中央 / 右栏 / 输入区 | `Ctrl+1` / `Ctrl+2` / `Ctrl+3` |
| 焦点循环 | `F6` |
| 切换右侧上下文栏 / 聚焦改动 | `Ctrl+G` |
| 下一待决定项 | `Ctrl+Shift+A` |
| 批准 / 拒绝 / 始终允许 | `y` / `n` / `a` |
| 关闭模态对话框 / 收起收件箱详情 / 取消运行中回合 | `Esc`（输入卡内联 `overlay` 列表不由此关闭） |
| 历史输入 | `Ctrl+P` / `Alt+N` |
| 展开/选择详情、打开详情 | `Ctrl+T`、`Alt+↑/↓`、`Ctrl+O` |
| 显示用量 tip | `Ctrl+U` |
| 粘贴图片 | `Ctrl+V` |
| 发送 / 换行 | `Enter` / `Shift+Enter` |

键位可在 `keymap.yaml` 的根级或 `fronts.gui` 覆盖；GUI 不认识的组合会在启动时报告并保留默认值。

## 11. 实现说明与边界

- Flet 壳层由 `app.py`、`shell.py`、`editor.py`、`workbench.py`、`inbox.py`、`palette.py`、`view.py`、`controller.py`、`projects.py`、`theme.py`、`workspace.py`、`widgets.py`、`resource_views.py`、`status.py`、`blocks.py`、`composer.py`、`render.py`、`dialogs.py`、`components.py`、`icons.py`、`keys.py`、`config.py`、`session.py` 等模块组成；`workspace.py` 保存面板树、标签、焦点与分割比例状态，并提供标签移动、边缘拆分、面板合并与折叠、按目标面板打开文件/会话的操作；`app.py` 递归渲染面板树并实现四边面板停靠与内容拖动落点，`shell.py` 的 `build_pane_tabs` 与会话行生成带 `Draggable`/`DragTarget` 的拖动源，`editor.py` 文件树行与 `workbench.py` 输入框分别提供文件拖动源与放置目标；会话与文件都作为面板内的一等标签；共享视觉抽象位于 `icons.py`（语义字形/Material 图标与状态色调表）、`components.py`（徽标、图标徽标、卡片、空态、分隔条、停靠手柄）与 `dialogs.py`（响应式对话框边界与通用表单/菜单表面）。`FletUI` 插件（`coco.flet.front`，由 `session.py` 承载旧单会话兼容路径）注册为 `coco.plugins` 的 `flet-ui` 入口并只提供 `ResourceFront`；`coco gui` 使用标签式工作台前端。`panels.py`、`inspector.py` 与旧 `ToolBlock` / 审批 / 用量值逻辑已移除，旧呈现契约 `ToolView`、`PanelView`、`Gate`、`Console` 不再被引用。
- 原生窗口标题栏通过 `window.title_bar_hidden` 与 `window.frameless` 隐藏；应用栏提供关闭按钮。使用 sway 等自带服务端窗口装饰的合成器若仍显示标题栏，需要给 `app_id=com.appveyor.flet` 配置 `border none`。
- 会话列表由 `Session` 资源投影提供，运行时端口不提供独立的历史会话目录接口。`Profile` 资源的 `select` 动作发出 `agent.profile.selected` 事件，由共享 `FrontHost` 转成 `/profile <name>` 发回驱动；profile 重启路径沿用驱动既有行为。
- 小于 1280 宽度时右栏默认收起，按需切换显示；分屏在窄宽度下自动改为上下堆叠，保留两侧独立草稿与聚焦路由。
- 工作区布局按项目保存在 `state.yaml` 的 `gui.workspace_layouts`：面板树、拆分比例、各面板标签顺序与活动标签、焦点面板、侧栏/上下文栏四边停靠、高度/宽度与显隐、侧栏模式。启动恢复时丢弃不存在的文件标签并弹出 toast 提示，无法匹配当前运行时的会话标签静默移除；畸形或空布局回退到默认会话面板。布局变化在渲染 tick 或关闭时写回，未变化时不重复写盘。
- 状态条在会话工作台模式下按 runtime 分组拼接 `status` surface 段（多 runtime 时带 runtime 前缀），并按宽度依次加入项目名、待决定计数与 `Ctrl+K command` 提示；打开文件时显示文件路径与修改状态。运行中的 `Task` 不作独立任务计数，以 `inbox` 的 `decision` 视图进入待决定；auto-review 由 `core/StatusItem` 的 `status` 视图进入状态条，待决定计数对应 `inbox` 的 `decision` 过滤。Inspector 的内容完全由 `inspector` surface 投影聚合，无固定页签。
- Flet 壳层尚未在真实显示器上接入自动化冒烟；测试使用伪页面、真实本地/进程运行时 echo 回显与无头组件树覆盖。当前代码与本文档为 GUI 基线标准。
