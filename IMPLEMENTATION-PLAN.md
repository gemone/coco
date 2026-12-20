# Flet GUI 实施计划

规格源：`docs/gui-design.md`。实现与规格有偏差时，改实现或改规格并记录，不留两套说法。

## UI 元数据、共享契约与前端内核

目标：定义前端无关的 UI 元数据与适配层，把 TUI 与 GUI 都依赖的接口、配置加载和前端行为集中到一处，TUI 观感与行为保持不变。

工作内容：

- 在 `coco.api.ui` 中定义 `UiRole`、`UiTone`、`UiNode`（`UiText`、`UiCode`、`UiDiff`、`UiImage`）、`UiCapabilities`；为 `ToolView` 增加可选的 `content` 节点序列，保留 `body` / `syntax` 回退与现有字段兼容；`PanelAction.tone` 使用 `UiTone`，内置面板的 `label` 改为语义标签，快捷键提示由宿主按 `key` 与键位表生成。现有显示契约的旧用法继续可用。
- 在 `coco.api.ui` 中定义 `Gate`、`Console`、`PanelFront` 协议；`coco.agent.capabilities` 保留同名再导出，驱动与现有前端改用契约面导入。前端形态声明按交互前端 / 行模式收敛，行模式判断改为显式能力或属性，面板注入与错误退出不再依赖 `"tui"` 字面值。
- 新建 `coco.agent.front`（或等价模块），从 `ChatUI` 提取与渲染无关的部分：`Front` 启动快照、命令目录、工具视图转发与元数据规范化（旧字段合成 `UiNode`、未知节点退化回退文本）、面板注册与服务循环、面板 intent 处理、审批 `always` 记忆、事件订阅与到视图回调的分发、`Bridge` 接线、就绪前调用排队。共享配置加载也放在这里：`status.yaml` 段序、`keymap.yaml` 根级共享映射与 `fronts.<id>` 覆盖、共享动作词汇表、每前端的 `UiCapabilities` 注册。
- `ChatUI` / `AgentUI` / `LineUI` 与 `ChatApp` 改为接在内核上；TUI 增加元数据到 Rich / Textual 的适配层，把 `UiNode`、`UiTone`、`UiRole` 映射为现有左栏字形、颜色与展开体，观感与输出保持不变。对外公开的类名、函数与行为保持兼容。
- 提取纯函数供前端共用：耗时与字符数格式化、文件改动解析（`write_file` / `edit_file` 结果到路径、动词、diff、增删行数）、附件解析与限额（沿用现有模块）、转写 Markdown 导出格式。
- 在 `coco-agent` 暴露公共的会话启动入口，供其他前端发行版调用；参数覆盖 profile、`--new`、`--resume`、`--model`、`--ephemeral`，并保留 profile 重启与退出码语义。

验收：

- 现有 `tests/test_tui.py`、`tests/test_bridge.py`、`tests/test_panels.py`、`tests/test_cli.py`、`tests/test_ui_contract.py` 通过；TUI 的审批按钮仍显示 `allow (y)` 等带键位提示的文本。
- 新增元数据测试，覆盖节点回退选择、旧 `ToolView.body`/`syntax` 规范化、`PanelAction` 键位提示生成、能力协商与未知节点退化；新增配置测试，覆盖 `status.yaml`、`keymap.yaml` 共享根与 `fronts.<id>` 覆盖、非法条目报告。
- 新增前端内核测试，覆盖工具视图转发（首非空、抛错报告一次并退回通用行）、面板注册与互斥、审批挂起到答复的完整链路、就绪前调用排队。
- 门禁通过：`uv run pytest`、`uv run ruff check packages tests`、`uv run pyright`、`uv run lint-imports`。

## coco-flet 包与最小可运行链路

目标：`coco gui -p echo` 能打开 Flet 桌面窗口，完成一次带工具调用的对话。

工作内容：

- 新建 `packages/coco-flet`：发行版元数据、入口点 `coco.plugins` 的 `flet-ui` 与 `coco.commands` 的 `gui`、工作区根依赖与 sources；`flet[desktop]` 依赖声明，`flet` 延迟导入。
- `FletUI` 实现 `Gate`、`Console`、`PanelFront`，接入共享前端内核；Flet 主线程运行页面，后台线程运行 anyio/trio 驱动；实现线程安全的界面投递与 `Bridge` 收发。
- `coco gui` 命令行参数与 `coco agent` 对齐；缺少 Flet 或桌面运行时在装配前报错并给出安装提示。
- 页面骨架：主题令牌、窗口尺寸与最小尺寸、顶栏、转写列、输入框、状态条；新增 `render.py` 把 `UiNode` / `UiTone` / `UiRole` 适配为 Flet 控件并声明 `UiCapabilities`；新增 `config.py` 读取 `gui.yaml` 与状态文件中的 GUI 偏好。实现用户块、agent 流式 Markdown 与定稿、思考块折叠与就地思考行、工具行的运行/完成/失败三态。
- 拦截窗口关闭：取消在途回合、关闭 bridge、等待驱动线程、销毁窗口；驱动侧结束（`/quit` 等）也关闭窗口。
- 接入命令提交、斜杠补全、模型面板与 `/model` 切换、会话面板与 `/new` / `/sessions`。

验收：

- `coco gui -p echo --model ...` 可完成一轮对话并切换模型；工具调用以铁轨行出现，流式文本节流重绘并在结束时定稿。
- 关闭窗口与 `/quit` 都能干净结束进程；profile 切换后重启到新 profile。
- 新增 `tests/test_flet_front.py`（用伪页面对象测试前端适配与线程投递）与共享格式函数测试。
- 门禁通过。

## 完整块语言、工具视图与面板

目标：TUI 已有的全部视觉与交互能力在 GUI 中可用，视图与面板协议保持一致。

工作内容：

- 工具行完整接入 `UiSpec.tool_view` 与元数据适配：标题、元信息、失败原因、折叠体、摘要行、耗时、语法提示；`content` 节点按能力渲染（代码、diff、图片及其回退文本）；展开体按语法高亮或按 diff 逐行着色，支持复制；单行结果不折叠；`alt+up` / `alt+down` 与 `ctrl+t` 选择与展开。
- 改动通知与右侧改动栏：解析文件改动，本轮首改自动展开，卡片可折叠、可复制 patch、点击通知定位卡片；窗口窄于断点时改为抽屉。
- 通用面板表面：覆盖 `options`、`form`、`bar`、`info` 各 `PanelView.kind`；面板互斥与 `bar` 占用输入框的规则与 TUI 一致；审批卡的 diff 预览着色与滚动；`PanelAction.key` 经键位动作映射。
- 查看器：`ctrl+o` 全量文本、`ctrl+u` token 记账、`/export` 与导出按钮；复制与导出取完整正文。
- 图片输入：`@path`、文件选择器、剪贴板取图、附件芯片、移除、错误通知与上限；用户块展示图片名与大小。
- 输入历史、`/changes`、`/profile` 等前端拦截命令、插件命令与未知命令提示。

验收：

- 用 echo profile 与测试用 provider 覆盖：多工具并行批次、失败工具、长输出折叠、思考流、审批允许/拒绝/始终允许、添加模型表单校验失败后重输、添加 provider、会话切换、压缩后重放、图片附件。
- `tests/test_flet_front.py` 覆盖各类面板表面与互斥、改动栏自动展开与关闭、审批期间输入禁用、元数据节点渲染与回退、工具视图抛错时退回通用行。
- 门禁通过。

## 交互细节、键盘与配置

目标：桌面操作手感与可访问性达到可日常使用的水准。

工作内容：

- 键盘：页面全局键盘事件到动作的分发；模态与输入框优先消费；`esc` 逐层关闭并在空闲时取消回合；审批待命时 `y` / `n` / `a` 生效；`keymap.yaml` 的共享根与 `fronts.gui` 覆盖加载、桌面键位映射、冲突与非法值报告。
- 滚动：跟随尾部、上翻停止跟随、回到底部按钮、新内容提示；发送消息强制回到底部；流式更新不打断阅读。
- 焦点管理：首屏聚焦输入框；面板打开时输入框退出焦点；模态关闭后焦点回到输入框；表单首个字段聚焦与 `enter` 提交。
- 主题：亮暗系统跟随与手动切换，语义令牌的亮暗映射，对比度检查；`gui.yaml` 与状态文件偏好的加载、优先级与损坏回退。
- 响应式：最小窗口尺寸、窄窗隐藏次要状态段、改动栏抽屉化。
- 可访问性：按钮 tooltip 与语义标签、状态文字与字形冗余表达、键盘可达全部主要操作。

验收：

- 键盘可完成一次完整对话、审批、切换模型与会话、导出；鼠标可完成同样路径。
- 主题切换不影响状态语义，窄窗布局不裁切输入框与审批按钮。
- 门禁通过。

## 打包、文档与整体验证

目标：发行版可安装可运行，文档与实现一致，干净工作树全绿。

工作内容：

- 打包校验：`coco-flet` 依赖与入口点正确；安装后 `coco ls` 与 `coco doctor` 识别 `flet-ui`；`coco gui` 在缺少桌面运行时给出可操作提示。
- 导入契约：`.importlinter` 增加约束，`coco.flet` 只依赖 `coco.api` 与 `coco.agent` 的公共模块，其他插件与 `coco.agent` 不依赖 `coco.flet`；插件仍只依赖 `coco.api`。
- 文档：`packages/coco-flet/README.md`、根 `README.md` 的命令与布局、`docs/architecture.md` 的包清单与分层说明；`docs/gui-design.md` 的状态更新为已实现；`docs/tui-design.md` 补充元数据适配后的实现说明（可见行为不变）。
- 与 TUI 的回归：在干净工作树运行 `uv run pytest`、`uv run ruff check packages tests`、`uv run pyright`、`uv run lint-imports`；实跑 `coco agent -p echo` 与 `coco gui -p echo` 完成一轮对话，确认共享的契约与面板行为一致。

验收：

- 干净工作树门禁全绿，`coco agent` 与 `coco gui` 的 echo 冒烟都可完成。
- 文档与实现一致，无未实现的分支或占位。
