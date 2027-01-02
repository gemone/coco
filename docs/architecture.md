Title: coco 最小核心
Author(s): gemo
Last updated: 2026-12-21
Status: 已实现

本文描述**当前代码**。

配置分层与声明式配置、存储授权、入口点发现、Profile 解析、能力求解、Context 所有权、事件总线、资源层（定义加载与静态校验、存储、watch、调谐、动作分发、迁移调度）全部就位；runtime 的装配序列与生命周期也在。
核心不含任何业务内容：没有 Agent Loop，没有 provider，没有工具，没有 UI 渲染。核心承载资源机制与契约；资源 kind 由插件定义并实现控制器；TUI 是资源消费者。`coco run` 装配后托管事件循环；`coco ls / explain / doctor` 只做发现与求解，不执行任何 `setup`（发现阶段会 import 插件模块）。

权威始终是代码，本文是它的影子。

## 判据

**一件事要先有机制才能被插件执行，那件机制就在核心；否则它是插件。**

三个检验：

1. 删掉它，空 Profile 还能启动吗？不能 → 在核心。
2. 它是「有且选一个」的能力，还是「多方叠加」的扩展点？两者都不进核心，核心只提供这两套机制。
3. 核心会因此认识某个业务名词（`openai`、`docker`、`react`）吗？会 → 它是插件。

## 流程图

```mermaid
flowchart TD
    caller([调用者]) -->|coco explain / doctor / ls| cli[coco CLI<br/><i>cli.py</i>]

    cli --> config[分层配置<br/><i>core/config.py</i><br/>浅合并与 import 拆解 → frozen 快照]
    config --> discover[入口点发现<br/><i>core/discovery.py</i><br/>读 coco.plugins 组]
    discover --> registry[Profile 注册表<br/><i>core/registry.py</i><br/>数据，不是代码]
    registry --> resolve[能力求解<br/><i>core/resolve.py</i><br/>排序 + 校验]
    resolve --> plan[静态规划<br/><i>core/plan.py</i><br/>无副作用]
    plan --> report([报告结果])

    cli -->|coco run| assembler[装配序列<br/><i>runtime/assembly.py</i><br/>按序 setup / 回滚 / 关闭]
    assembler --> ctx2[Context<br/>能力表 / 所有权账本]
    assembler --> host[事件循环宿主<br/><i>runtime/app.py</i>]

    subgraph bus_inner [事件总线内循环 core/bus/]
        direction TB
        emit[emit<br/>同步入队] --> queue[[优先级堆<br/>有界]]
        queue --> pop[派发循环<br/>弹出队首]
        pop --> handler[邮箱 per 订阅者<br/>各自 task 执行]
        handler -->|再次 emit| queue
        pop -->|撞交付预算| overflow1[BusOverflow]
        queue -->|撞队列容量| overflow2[BusOverflow]
    end

    ctx[Context<br/><i>core/context.py</i><br/>能力表 / 钩子 / 所有权账本] -.->|emit| emit

    api[coco.api<br/>契约面 · 独立发行版] -.->|只允许 import 这里| config
    api -.-> discover
    api -.-> resolve
    api -.-> ctx
    api -.-> bus_inner

    classDef core fill:#1f2937,stroke:#6aa9ff,color:#e5e7eb
    classDef edge fill:#111827,stroke:#46f9b8,color:#e5e7eb
    classDef contract fill:#1f2937,stroke:#b388ff,color:#e5e7eb
    classDef inner fill:#111827,stroke:#ff9457,color:#e5e7eb
    class cli,config,discover,registry,resolve,plan,ctx core
    class caller,report edge
    class api contract
    class emit,queue,pop,handler,overflow1,overflow2 inner
```

## 分层

| 层 | 内容 | 可以 import |
|:---|:---|:---|
| `coco.api` | 契约面：数据模型、`Plugin`（含 `resource_files` / `migration_dir` 声明）、`Context` 协议（含资源接口）、追踪上下文、provider 门面（`Model`）、会话存储契约（`Sessions`/`SessionInfo`）、工具契约（`Tool`）、命令扩展点（`Command`）、会话上下文扩展点（`SessionSpec`）、系统提示词扩展点（`SystemSpec`）、一次性指导扩展点（`TurnNotesSpec`）、资源契约（`ResourceDefinition` / `Resource` / `ResourceIntent` / `ResourceRef` / `ActionResult` / `CommandResult` / `IntentReply` / `ResourceEvent` / `ResourceController` / `ReconcileApi` / `ResourceWatch` / `ResourceApi`）、UI 协议端口与帧（`coco.api.front`）、hookspec 标记、错误类型 | 无 coco 层 |
| `coco.core` | 机制：配置、发现、Profile 注册表、求解、静态规划、Context、事件总线、资源定义加载与校验、资源存储、迁移执行、资源运行时 | `coco.api` |
| `coco.runtime` | 生命周期：装配序列、回滚、关闭、事件循环宿主、事件日志宿主 | `coco.core`、`coco.api` |
| `coco.cli` | 界面：`ls` / `explain` / `doctor` / `run` / `secret set·list`，外加经 `coco.commands` 入口点发现的应用命令 | 全部 |
| `coco.agent` | 应用层：agent 循环（工具回合）、共享前端消费内核、TUI / 行模式、`coco agent` / `coco chat` 入口 | 全部 |

方向单向，`.importlinter` 强制（做过负向验证）：

- `coco.api` 不 import `coco.core` / `coco.runtime` / `coco.cli` / `coco.agent`；
- `coco.core` 不 import `coco.runtime` / `coco.cli` / `coco.agent`；
- `coco.runtime` 不 import `coco.cli` / `coco.agent`；
- `coco.core` / `coco.runtime` / `coco.cli` 不 import 任何插件包；
- 各插件发行版只 import `coco.api`，彼此互不 import（`plugins-are-independent`）。

`coco.api` 是独立发行版 `coco-api`，`coco` 依赖它、反向不成立。全部发行版共用顶层目录 `coco/`，按 PEP 420 隐式命名空间包组织——谁都不提供 `coco/__init__.py`，各自贡献自己的子树。

## 包布局

```
packages/
  coco-api/                 # 发行版 coco-api
    src/coco/api/
      models.py             # Message / TextPart / ImagePart / ToolCall / Session / Event / Provenance / EventKind（含 RESOURCE_ADDED/MODIFIED/DELETED）
      plugin.py             # Plugin 基类（provides / config_spec / stores / requires / wants / resource_files / migration_dir）
      context.py            # Context 协议（能力、钩子、资源接口：resources / register_resource_controller / list / watch / apply / request_resource_reconcile / set_resource_session / purge_resource_namespace）
      resources.py          # 资源契约：字段级定义、schema、实例、意图、结构化回执与领域结果、事件、控制器、ReconcileApi、ResourceApi
      notices.py            # 通用发布辅助：publish_status（core/StatusItem 创建/同 spec 无操作/变更时按版本 patch）与 publish_notice（core/Notice，名带来源前缀与随机后缀）
      front.py              # UI 协议：RuntimeRef / FrontEvent / FrontSnapshot / DefinitionFrame / ResourceSnapshotFrame / ResourceEventFrame / IntentFrame / IntentReplyFrame / RuntimePort / RuntimeHost
      config.py             # 配置模型（msgspec，frozen；Section 基类与 core 节）
      tracing.py            # Trace 与 push / pop（因果链 + 流，ContextVar）
      hooks.py              # 扩展点标记（hookspec / hookimpl）；SessionSpec 声明会话上下文修改契约，SystemSpec 声明系统提示词契约，TurnSpec 声明回合守卫契约（TurnSnapshot → TurnVerdict | None），TurnNotesSpec 声明一次性指导契约（turn_notes → 文本 | None，循环在每次模型调用前以会话、spec 与上一轮已执行调用咨询，文本随该次调用发出、不落账本），ToolReviewSpec 声明工具审查契约，FinishSpec 声明最终答案验收契约（review_finish(session, spec, reply, model, closing) → 纠正文本 | None，循环在提交无工具回复前以 closing=False 咨询、在收尾回合以 closing=True 咨询；打回时该回复不落账本，收尾打回则落 marker 且无修复轮；pluggy 只传实现声明的参数，未声明 closing 的实现照常受咨询、其纠正同样拒绝收尾；声明 closing 时不能带默认值（pluggy 不投递带默认值的参数，`closing: bool = False` 永远看到 False）；失败 fail-open；model 是当回合的适配器，审查器可以用它发起自己的模型调用），CommandSpec 声明 run_command 的命令策略契约（command → serve/deny/None），WriteSpec 声明写入后观察契约（after_write → note | None，写工具在写入后调用，不可否决）；另有共享的 `TOOL_REFUSAL_PREFIXES`（工具错误、参数无效、未知工具、拒绝、命令规则/门槛/自动审查拒绝及 `(auto-review denied|escalated|unavailable` 包装的公共前缀），循环的无信息/工具错误表、工具视图、资源投影与呈现辅助共用它，避免四处漂移
      errors.py             # 错误类型（含 BusOverflow / BusClosed、ResourceNotFound / ResourceConflict / ResourceValidationError / ResourceCursorExpired / ActionRejected / MigrationError）
      provider.py           # Model 协议、ModelSpec、FacadePlugin 基类
      sessions.py           # Sessions 协议与 SessionInfo（会话存储契约）
      history.py            # PromptHistory 协议（输入环契约：current / append）
      tools.py              # Tool 协议与工具扩展点（hookspec + ToolPlugin；ToolsSpec.tools(session, spec) 贡献本回合工具，background_jobs 报告仍在运行的后台任务数；ToolGuidanceSpec.tool_guidance(session, spec, tools) 向系统提示词贡献工具使用说明）
      __init__.py           # re-export 契约面
  coco/                     # 发行版 coco
    src/coco/
      cli.py                # ls / explain [plugin] / doctor / run / secret + 入口点发现的应用命令
      core/
        config.py           # 分层配置与合并（含 import 拆解）
        sections.py         # 插件节按声明校验与定义渲染（coco explain 的定义面）
        constants.py        # 可调常量（容量、预算、宽限）集中地
        discovery.py        # 入口点发现
        registry.py         # Profile 注册表
        resolve.py          # 能力求解、拓扑排序、选择校验；末尾加载并静态校验资源定义与迁移（Plan.resources）
        context.py          # 能力表、钩子注册、所有权账本、资源运行时宿主与资源接口转发
        resources/          # 资源层机制（核心不承载业务 kind）
          definitions.py    # 发现与规划期加载 YAML 定义、规范化、静态校验、核心内置 Notice/StatusItem、迁移目录校验
          store.py          # 统一存储接口：MemoryStore / SQLiteStore（WAL、事务、版本表、迁移审计表）
          migrations.py     # YAML 声明式操作与隔离 SQL SQLite 迁移执行、up/down 文件选择
          runtime.py        # ResourceRuntime：定义/控制器账本、缓存、watch、调谐与退避、动作调度、会话作用域、升级/降级迁移、隔离与 dispose/shutdown
          __init__.py       # re-export 资源层符号
        bus/                # 事件总线，按职责拆开
          bus.py            # EventBus 门面：只决定何时在四个协作对象间移动
          queue.py          # 唯一的优先级出队实现，入口与邮箱共用
          intake.py         # 入口队列、seq 与 trace 戳记、生产锁
          router.py         # 订阅表、(trace, 订阅) actor 与按事件类型的路由索引
          mailbox.py        # 订阅句柄（含唯一 id 与流名）
          liveness.py       # 忙/闲信号、处理器计数、轮预算、毒化标记
          host.py           # actor 所在 task group，跨线程唤醒
          __init__.py       # re-export EventBus
        plan.py             # 发现 + 求解，无副作用（Plan 携带 resources 定义与迁移声明）
        yaml.py             # 一处 YAML 读写
        paths.py            # 一处目录解析（XDG / 平台目录；state/data home 走 env > config > 默认）
      runtime/              # 生命周期，核心之外（驱动注入接缝：extra 由调用方带 key）
        app.py              # 启动与关闭序列（drive 是驱动者的协作点）
        assembly.py         # setup / 回滚 / 关闭
      profiles/
        default.yaml        # plugins: []，空装配
  coco-agent/               # 发行版 coco-agent：应用层，全部以扩展接入
    src/coco/agent/
      capabilities.py       # Loop / Toolset / ResourceFront + 内部 DriverChannel / ApprovalSeat——应用自己的能力
      command_result.py     # run_command 结果头解析：可选 timeout-cap 通知 + exit <n> (in <path>)，仅取首个 stdout:/stderr: 之前；loop 与 plan 共用
      loop.py               # agent-loop：工具回合循环（审批串行、执行并行、账本按调用序）；注册资源控制器并投影 Turn/Approval/ToolCall/Change/SessionUsage/UsageRecord/Model/Provider/Profile/Command
      resources/            # 资源定义 YAML（turn/approval/tool_call/change/session_usage/usage_record/model/provider/profile/command）与投影控制器（AgentProjection / CatalogProjection）
      plan.py               # plan-loop：结构化 YAML 计划、工作日志与 JSON 复核报告、固定 PLAN→EXECUTE→REVIEW 状态机（不实现 Loop）
      bridge.py             # trio 宿主与 TUI 线程的交接（行、取消、审批答复、资源意图与 ResourceCall、关闭）
      front.py              # 共享前端宿主 FrontHost：只提供 ResourceFront、启动快照、命令目录、资源意图服务器、事件分发与资源动作事件转接
      presentation.py       # UI 侧清单模型、共享视图/动作表与本地投影辅助（绑定、格式、条件）
      tui_presentation.py   # TUI 呈现清单：共享表加 TUI 专属视图（ToolCall inspector）
      front_kernel.py       # UI 侧资源内核 FrontKernel：按 runtime 保存定义/list-watch，用所持清单本地投影、跨 runtime 聚合、动作表单与意图构造
      present.py            # 共享纯函数：封闭格式值渲染（format_value）
      tui_render.py         # TUI 通用呈现渲染器：surface/component → Rich/Textual、封闭格式与正文格式渲染
      keymap.py             # 终端前端键位表：默认绑定与 keymap.yaml 根级、fronts.<id> 覆盖的读取
      statusbar.py          # 状态栏段布局：默认值与 status.yaml 的读取
      runtime/              # 本地/进程运行时宿主、RuntimeFrontHost、daemon 与 stdio wire 协议（字段级定义、资源快照/事件、意图与领域结果编解码）
      catalogue.py          # provider 配置 → provider/model 选择项与 ModelSpec
      state.py              # state.yaml：记住上次 provider/model 选择
      chatui.py             # ChatUI / AgentUI / LineUI：ResourceFront 插件、行模式 ApprovalSeat 与驱动通道；tui.py 以 PEP 810 lazy import 延迟到首个 TUI 会话
      tui.py                # 资源消费 TUI（ChatApp + FrontKernel + 通用 surface 渲染；见 docs/tui-design.md）
      cli.py                # coco agent / coco chat 入口：恢复选择、/model、/reload、/new、/sessions、/compact、审查徽标、超限提醒；按会话记录与恢复模型选择，切换会话时 set_resource_session
      commands.py           # agent-commands：内置命令插件（/tools、/config）与 RUNTIME_COMMANDS 目录
      provider.py           # agent-echo：EchoModel 参考实现（Model 来自 coco.api）
      profiles/agent.yaml   # plugins: [tools, web-fetch, agent-loop, sessions, compaction, instruction, skill, browser, auto-learning, clock, context, auto-review, agent-commands, trace, work-guard, plan-loop]
      profiles/echo.yaml    # agent 的插件列表加 agent-echo，但不含 work-guard；work-guard 在 agent 与 code profile 里（测试与开发）
  coco-provider-openai/     # 发行版：Chat Completions 与 Responses 双适配器（convert.py / convert_responses.py，官方 SDK）
  coco-provider-anthropic/  # 发行版：Messages API（convert.py，官方 SDK）
    # 两者只依赖 coco-api：实现 coco.api.provider.Model，自带各自 profile。
    # provider 实例由配置描述：provider 节下每个名字一节，用 type 指定适配器，
    # url / secret / headers / timeout / extra_body 描述连接，secret 是
    # credentials.yaml 里的条目名。每个模型一节认 id / params / meta 与可选
    # cache 策略：id 是线格式模型 id，params 作为请求参数透传，meta 是自由
    # 元数据、永不发给 API，cache 缺省关闭。选择 id 是 provider/model，由 chat 驱动选定；每次调用传一份
    # ModelSpec，适配器不读配置。
  coco-tools/               # 发行版：内置编码工具集（read_file / read_document / write_file / edit_file / run_command / task / glob / grep）与 web 工具（web.py 装运：web_fetch：GET → 首行页面 `<title>`（有的话），trafilatura 主内容 Markdown，render=true 走可选 playwright 渲染（`coco-tools[render]` extra）；web_search：Brave key 或无键 DuckDuckGo Lite→Bing 回退，插件入口键 web-fetch）；views.py 逐工具提供中性呈现数据 ToolDisplay，builtin.py 与 web.py 注册内部 ToolDisplaySpec.tool_view 并把呈现数据经投影控制器写入 ToolCall.status；resources/task.yaml 声明 Task 与后台任务控制器；run_command 带 timeout（默认 60s，前台上限默认 180s，可经 `tools.timeout_cap` 调整）与 background（返回 task id、忽略 timeout），task 负责 status / logs / stop / list；进程在独立进程组启动，超时、`task stop` 与 teardown 共用 kill helper（POSIX `start_new_session`+`killpg`，Windows `CREATE_NEW_PROCESS_GROUP`+`taskkill /F /T /PID` 回退 `proc.kill()`），Windows 不探测后台幸存进程
  coco-sessions/            # 发行版：JSONL 回合日志会话存储（插件 sessions，能力 Sessions 来自 coco.api）；resources/session.yaml + SessionController 投影 Session 资源
  coco-history/             # 发行版：输入历史（插件 history，能力 PromptHistory 来自 coco.api；每个会话一个输入环，随 sessions 的生命周期事件切换）
  coco-compaction/          # 发行版：会话上下文压缩（插件 compaction，实现 SessionSpec.session_context）
  coco-context/             # 发行版：系统提示词的基础片段（插件 context，实现 SystemSpec.system_context：基础指令 + 配置的 instructions 追加文本）
  coco-clock/               # 发行版：以一次性指导注入当前本地时间（插件 clock，实现 TurnNotesSpec.turn_notes：读数与上次交付给该会话的不同时才返回一行 ISO 8601 加英文星期）
  coco-instruction/         # 发行版：指导文件（插件 instruction，实现 SystemSpec.system_context：全局与项目的 AGENTS.md / CLAUDE.md、instruction 目录的 *.md；TurnNotesSpec.turn_notes：触发后的一次性指导）
  coco-skill/               # 发行版：技能（插件 skill，实现 SystemSpec.system_context：技能目录与 /skill 排队的正文；ToolsSpec.tools(session, spec)：按需加载正文的 skill 工具；CommandsSpec.commands：/skills 与 /skill）；resources/skill.yaml + 控制器投影 Skill 资源并提供 load / check 动作
  coco-browser/             # 发行版：浏览器验证（插件 browser，ToolsSpec.tools(session, spec)：browser 工具 open/eval/console/close，Playwright 按 `browser.executable` > `COCO_BROWSER` > 平台候选（Linux PATH 的 `google-chrome-stable`/`google-chrome`/`chromium`/`chromium-browser`、macOS `/Applications` 下的 Chrome/Chromium、Windows PATH 的 `chrome.exe`/`msedge.exe` 与 Program Files/LocalAppData；Windows 存在即算可执行）> Playwright 内置浏览器解析，或经 connect_over_cdp 接现有端点；ToolGuidanceSpec.tool_guidance(session, spec, tools)：先验证再汇报）
  coco-auto-learning/       # 发行版：项目记忆（插件 auto-learning，实现 HistorySpec.history_messages：把本项目捕获并蒸馏的 .agents/coco/memory.md 注册进会话；CommandsSpec.commands：/learn 与 /memory；捕获当前会话的用户消息，可选模型蒸馏成四节笔记）
  coco-trace/               # 发行版：把事件总线的完整执行流落成 JSONL 轨迹（逐行显式 LF；插件 trace，与 session 账本分离）
  coco-code-agent/          # 发行版：代码 agent（插件 code-prompt 贡献编码指令片段；自带 profiles/code.yaml，含 sessions、clock、context 与 instruction）
  coco-auto-review/         # 发行版：工具调用自动审查（插件 auto-review，实现 ToolReviewSpec.review_tool）
  coco-work-guard/          # 发行版：回合工作守卫（插件 work-guard，实现 TurnSpec.turn_guard：无进展/重复/验证循环/实际耗时/轮数预算）
  coco-monitor/             # 发行版：监控角色（插件 monitor，提供 Model 适配器：包住真实适配器，对「工作未完成」的回复做一次独立审查，回传方向并重试；不改主循环）
  coco-meter/               # 发行版：计量（插件 meter，提供 Model 适配器：包住真实适配器累计 Message.usage，另供只读 meter 工具报告累计 input/output、按模型分开的最近与峰值 input、运行时间与窗口余量）
  coco-notebook/            # 发行版：Jupyter notebook 读写（插件 notebook，ToolsSpec.tools：notebook_read 渲染各单元格 source 与输出摘要，notebook_edit 以 replace_source / insert / delete 改写单元格，保留 outputs、execution_count、id 与 metadata 并原子写入，拒绝不能解析为 notebook 的文件；ToolGuidanceSpec.tool_guidance：.ipynb 用这两个工具而非 read_file/edit_file）
  coco-mcp/                 # 发行版：MCP 客户端（插件 mcp，官方 mcp SDK；stdio `command` [+ `env`] 与 Streamable HTTP `url` [+ `headers`/`secret`]，`enabled: false` 保留条目不启动；ToolsSpec.tools(session, spec) 按服务器发现的工具生成 `<server>__<tool>`（`prefix: true`）工具，inputSchema 原样、readOnlyHint 决定 read_only，其余默认非只读；ToolsSpec 结果映射：TextContent 拼接、ImageContent 转为提及 mime 与字节数的占位文本（#47）、EmbeddedResource/ResourceLink 转 URI 行、isError 抛错、max_result_chars 截断；启动失败每台服务器报一次 category `mcp` 的 ERROR 并标记不可用，调用掉线重连一次，tools/list_changed 刷新；CommandsSpec.commands：`/mcp` 列出服务器状态、`/mcp reload` 重跑发现；关闭时取消任务并关闭会话与传输、终止 stdio 子进程）
```

真实的模型 provider 是各自的发行版：导入层只依赖 `coco-api`，实现 `coco.api.provider.Model` 并以自己的名字注册为插件；包间的相互适配发生在契约层。一个适配器（`type`）服务任意个 provider 实例与模型；选择 id 是 `provider/model`，由 chat 驱动在会话里决定。适配器不读配置、不缓存选择：每次调用拿一份完整解析的 `ModelSpec`。自带的示例 profile 以数据列出应用插件（`agent-loop`、`tools`），因此 provider 发行版在打包层声明对 `coco-agent` 与 `coco-tools` 的依赖。
多角色协作不另起循环：`coco-monitor` 把自己做成一个 `Model` 适配器，驱动的 provider 配置用 `type: monitor` 选中它，它把调用原样转给内层适配器（`monitor.inner`），只在回复不带工具调用且自述「未完成」时才介入——用独立角色提示、任务与最近工具结果的压缩视图做一次不带工具的判定，回答 `ACCEPT`（原样释放回复）或 `CONTINUE: <下一步>`（以人工消息回传给 agent 并再调一次内层，agent 若返回工具调用则回合自然继续）。审查可路由到另一个模型（`monitor.model`）或另一个端点（`monitor.url`/`monitor.secret_name`）；失败一律 fail-open，连续审查次数每回合受 `monitor.max_retries` 限制（以回合 trace 为键按回合累计，新回合清零）、主 agent 每次有进展即重置。裁决以 `guard` 事件（`action="monitor"`）与 `correction` 事件（`reason="monitor_direction"`）留痕。`coco-meter` 同样是一个 `Model` 适配器（插件 `meter`，provider 配置用 `type: meter` 选中），把调用原样转给 `meter.inner` 指定的内层适配器，返回后累计 `Message.usage` 的 `input_tokens` / `output_tokens` 与 `cache_read_input_tokens` / `cache_creation_input_tokens`，`input_tokens` 为含缓存的完整 prompt，并按模型 id 分开记录最近一次与峰值的完整 input（没有 usage 的调用不改变这两项与当前模型）。同名只读工具 `meter` 报告累计值、运行时间与 `meter.windows`（模型 id → 上下文窗口）给出的余量，余量按同一模型的峰值计算，未配置的模型报未知。计数范围是门面看见的调用——循环主调用、纠正与收尾、工具审查、`/compact`、最终答案验收门（经当前适配器时）；门面自己的额外调用走它自己的 inner（monitor 的审查调用走 monitor 的 inner），meter 作为 monitor 的 inner 时能数到那一跳，meter 包住 monitor 时数不到，嵌套时把 meter 放在最内层数得最多；插件自选适配器的调用（`auto-learning` 的蒸馏、验收门自己的模型）永远数不到。`inner` 指向 meter 自身在 setup 时拒绝，两个门面互指的环在首次调用时拒绝。计数是进程累计而非按回合：`Model.complete` 不带会话与回合身份，回合级精确值由 `TurnSnapshot` 提供。

扩展插件经资源 API 发布状态：`coco-auto-review`、`coco-work-guard`、`coco-auto-learning`、`coco-monitor` 与 `coco-instruction` 创建 `core/StatusItem`；其中具备异步发布能力的 `coco-auto-review`（deny/ask）、`coco-auto-learning`（初始化失败/蒸馏完成）与 `coco-monitor`（方向/失败）另行发布 `core/Notice`，`coco-work-guard` 与 `coco-instruction` 的同步钩子只发布 `StatusItem`。`coco-trace` 订阅并记录 `resource.added/modified/deleted` 总线事件；trace、记忆正文与转录仍写各自领域存储。

## 事件总线的内循环

入口与每个邮箱共用同一种优先级堆；派发按 `(trace, 订阅者)` 建 actor。`EventBus` 的 `capacity` 与 `budget` 两个构造参数定入口容量与轮预算，默认值即 constants 里的常量。

```
emit(e)  →  [入口优先级堆]  →  派发
                                    ├→ actor(trace1, 审计)   邮箱 → task → handler
                                    ├→ actor(trace1, 渲染)   邮箱 → task → handler
                                    └→ actor(trace2, 审计)   邮箱 → task → handler
```

**一个 actor 管一条 trace 在一个订阅者上的全部事件，一次只处理一条。** 同一流程的事件因此绝不会并发处理，日志是一条序列而不是交织。不同 trace 是不同 actor，彼此并发——一条慢流程拖不住别的。

三条性质，设计主要就是在保住它们同时成立：

**生产者永不等待。** `emit` 追加后立即返回，同步的，所以在任何地方都能调——包括处理器内部，那正是订阅者响应事件的方式。

**订阅者互不等待。** 同一 trace 的两个订阅者是两个 actor：慢的那个在自己邮箱里积压，别人察觉不到。

**一个 actor 内顺序是完整的。** 同一 trace 的两条事件到达同一订阅者时，先按优先级、再按到达顺序（`seq`）。跨 actor 不做排序保证——它们是独立流程。

**生产者可以在任何线程。** `emit` 在锁内入队；从事件循环之外的线程调用时，唤醒通过 trio 的 `run_sync_soon` 调度回循环——总线跑在 trio 上：跨线程唤醒必须是「发完就走」，而 anyio 只提供会阻塞生产者的 `from_thread.run_sync`，所以直达后端原语，不做后端探测。处理器仍只在循环线程执行。

调用图里唯一的环是「处理器自己 emit」，这是允许的，下面第一条规则保证它不递归。

**交付永不内联。** 处理器里的那次 `emit` 只追加到全局队列，不重新进入派发。新事件排在当前事件之后，于是栈深恒定，无论级联多深。

核心的事件词汇在 `EventKind` 里：`TURN_STARTED` / `ASSISTANT_REASONING` / `ASSISTANT_DELTA` / `ASSISTANT_FINISHED` / `TOOL_STARTED` / `TOOL_FINISHED` / `REVIEW` / `TURN_FINISHED` / `ERROR` / `CORRECTION` / `RETRY` / `ROLLBACK` / `GUARD` / `RESOURCE_ADDED` / `RESOURCE_MODIFIED` / `RESOURCE_DELETED`，由 agent 循环与资源运行时发出；`Event.kind` 本身是普通字符串，插件事件是生产者自己的、按入口点名命名空间的字符串（如 `sessions.begun`、`history.appended`），核心枚举里没有它们。`detail` 载荷约定见 `EventKind` docstring：`TURN_STARTED` 带 `{"session", "model"}`，回合开始时的会话 id 与模型 id；`ASSISTANT_REASONING` 带 `{"text"}`，一段思考；`ASSISTANT_DELTA` 带 `{"text"}`，一段正文；`ASSISTANT_FINISHED` 带 `{"reply"}`，一次已提交模型调用的权威回复，已提交回复另带 `{"model"}` 与（provider 报告计量时）`{"input_tokens", "output_tokens"}`（缓存计量另带 `cache_read_input_tokens`/`cache_creation_input_tokens`，`input_tokens` 为含缓存的完整 prompt），失败、标记或回滚关闭的 finish 只带 `{"reply"}`；`TURN_FINISHED` 带 `{"reply"}`，本回合的最终回复，失败时另带 `{"error"}` 类别（如 `quota`）；`REVIEW` 带 `{"call", "text"}`，一次审查报告——审查器不可用、allowed、`ask` 升级与操作者拒绝都落这里；`ERROR` 带 `{"category", "text"}`（provider 提供了 HTTP 状态码时另带 `{"status"}`），一次中止回合的 provider 错误全文（如 429 原文），fail-open 的插件失败（如 `finish_gate`）也落这里而回合继续；`CORRECTION` 带 `{"text", "reason"}`，一条不落账本、只随下一次调用发出的纠正提示（`reason` 如 `truncated_empty`、`round_limit`、`finish_gate`）；`RETRY` 带 `{"reason", "attempt"}`，一次即将替换掉不落账本回复的纠正调用；`ROLLBACK` 带 `{"reason"}`，一条被丢弃的分叉尝试；`GUARD` 带 `{"action", "reason", "rounds", "model_calls", "tool_calls", "elapsed_seconds", "no_progress_streak", "max_repeat", "input_tokens", "output_tokens"}`（缓存有计数时另带 `cache_read_input_tokens`/`cache_creation_input_tokens`），一次回合守卫裁决——`action` 是 `nudge` 或 `stop`，`reason` 是触发规则，计数与计量均为数字，`input_tokens` / `output_tokens` 是截至该快照每次模型调用（含被丢弃的尝试）报告计量的累计；收尾回合在最后一次快照之后，不计入快照，其计量随该次提交的 `ASSISTANT_FINISHED`；`category` 是适配器按状态码归一化的原因（`rate_limited`/`auth`/`server`/`provider`），core 按契约匹配、不解析文本；`RESOURCE_ADDED` / `RESOURCE_MODIFIED` / `RESOURCE_DELETED` 带 `{"kind", "namespace", "name", "resource_version"}`，由资源运行时在提交后发出，不携带资源全文。

## 优先级

事件带 `priority`（`LOW` / `NORMAL` / `HIGH`，默认 `NORMAL`），两层都按它出队：

- **入口**：派发每轮取最高的非空队列，HIGH 可以越过先入队的 NORMAL；
- **actor 邮箱**：积压同样按优先级出队，同级内保持 emit 顺序。

两处规则一致，所以「优先级」只有一个意思。代价也一致：持续的 HIGH 流会把 LOW 饿死。跨 actor 的优先级不构成抢占——另一个 trace 里正在执行的处理不会被 HIGH 打断。

## 追踪

两个标识，轴不同：

| 标识 | 在哪 | 含义 |
|:---|:---|:---|
| `trace_id`（事件） | `Event.trace_id`，`emit` 时填 | 因果链。顶层 emit 开一条（`t{seq}`），处理器内 emit 继承当前链，所以跨插件的级联是一条 |
| `stream`（订阅） | `Subscription.stream` | 流标识。插件通过 `ctx.subscribe` 订阅时自动带上 `插件:订阅名`，与经过它的因果链无关 |

处理器内用 `coco.api.tracing.current()` 同时拿到两者；出了处理器就是 `None`。这样一行日志既能归到「哪个插件的哪条流」，也能与同一次请求的其他日志串起来，不用把标识塞进每个参数。

**循环有两道界。** 不收敛的级联必须失败，而它有两种形状，一道界不够：

| 形状 | 例子 | 队列长度 | 由谁拦 | 抛出的信息 |
|:---|:---|:---|:---|:---|
| 净零增长 | A emit B、B emit A | 弹一个补一个，**不变** | 交付预算（一次稳定轮内最多 10000 条） | `dispatch budget exhausted …` |
| 突发 | 一次派发里 emit 50 条 | 真的增长 | 入口容量（1024） | `the intake is full …` |
| 单个订阅者掉队 | 某个邮箱积压 | 该订阅者自己的队列增长 | 邮箱容量（256） | `subscriber '…' mailbox is full …` |

预算按**一轮**算：从忙到闲算一轮。长会话跨很多轮、各自清零；环路永远出不了第一轮。容量界对净零环路永远不触发——这是实现时实测撞到的。

两类都抛 `BusOverflow`。还有第三道界：单个订阅者的**邮箱容量**（256）——它发现的是「某个订阅者跟不上」，报错点名该订阅者。

**邮箱满了由派发循环发现**（它不 await，抛不出去），所以记在总线上，在下一次 `emit` 或 `drain` 时报出，而不是从后台任务里抛。它在处理器里会被重新抛出，不被当作普通处理器异常吞掉。

三条使用纪律是响亮的：处理器内调 `drain()` 会被拒绝（它等的是自己）；同一个 `EventBus` 只进一次，二次进入拒绝；错误收手（`on_error`）自己抛异常会被包容——总线要活得比自己的错误报告者长。

派发循环没有停止标志：取消宿主它的任务组即停止。

## 资源层

资源层把插件面可见状态收束为字段级声明式资源：核心只承载资源机制与契约，具体 kind 由所属插件以 YAML 声明定义、以 Python 实现控制器；资源定义只含字段 schema、动作输入 schema 与不可变路径，不含视图、节点树、标签、色彩或能力协商。TUI 拥有呈现清单与渲染器，在 UI 进程内把普通资源字段投影成自己的视图，并通过带版本的运行时协议消费定义、list-watch 数据并回发意图。完整规格、字段表与验收见 `docs/resources-design.md`。

### 契约面 `coco.api.resources`

- `ResourceDefinition` 声明所有者插件键、本地 kind、`scope`（`session` / `assembly` / `user`）、`retention`（`ephemeral` / `session` / `durable`）、`SchemaSpec`（spec / status 的规范化 `FieldSpec` 元组）、`ActionSpec`（名称、kind 级/实例级、静态参数与输入 schema）、不可变字段路径、调谐并发度、发行版版本与 `schema_hash`；全称类型是 `<plugin-key>/<Kind>`。
- `Resource`（`kind`、`ObjectMeta`、`spec`、`status`）与 `ObjectMeta`（`uid`、`resource_version`、`generation`、`labels`、`annotations`、`created_at`、`schema_version`、`schema_hash`、`namespace`、`name`）都是普通可序列化数据。
- `ResourceIntent` 是唯一写路径：`create` / `update` / `patch` / `delete` / `action`；`IntentReply` 携带成功/失败、结构化错误（`error`、`error_code`、`error_field`）、可选领域结果载荷与受影响 `ResourceRef`；`ActionResult` / `CommandResult` 描述控制器返回的领域结果；`ResourceEvent` 承载已提交变更。
- `ResourceController`（`reconcile`、`on_action`、`on_deleted`，可选 `migrate`）与 `ReconcileApi`（`resource`、`status`、`apply`）；`ResourceApi` 暴露 `definitions`、`definition`、`get`、`list`、`watch`、`apply`、`request_reconcile`、`activate_session`、`leave_session`、`purge_namespace`；`ResourceWatch` 提供 `cancel()`。
- 错误类型：`ResourceNotFound`、`ResourceConflict`、`ResourceValidationError`、`ResourceCursorExpired`、`ActionRejected`、`MigrationError`；坏声明与控制器注册错误用 `ContractViolation`。
- 总线事件词汇：`RESOURCE_ADDED`（`resource.added`）/ `RESOURCE_MODIFIED`（`resource.modified`）/ `RESOURCE_DELETED`（`resource.deleted`），detail 为 `{kind, namespace, name, resource_version}`，不携带资源全文。

### 核心资源运行时

- **规划期加载与静态校验**：`resolve.solve` 末尾对各插件调用 `load_plugin_resources`，读取 `Plugin.resource_files` 与 `migration_dir` 的 YAML，规范化定义、注入入口点分发版本、计算 schema 哈希，并校验未知键（含 `views` 等呈现键与动作 `label` / `tone` / `key`）、字段定义、作用域/保留组合、动作、不可变路径、迁移目录与 YAML 迁移；重复全称类型（含与核心内置 kind 冲突）在规划期失败。结果作为 `Plan.resources` 传入运行时。
- **账本与所有权**：`ResourceRuntime` 先注册内置 `core/Notice`、`core/StatusItem` 及其控制器，再注册计划定义；插件 setup 期间经 `ctx.register_resource_controller(kind, controller)` 注册控制器，定义与控制器一一对应、重复控制器被拒，注册记在插件键下。`dispose_owner` 取消该 key 的 watch、排队与在途调谐，撤销控制器与定义、移除迁移声明，清除内存实例并广播 ephemeral 删除；持久行保留。`reload_sync` 为活动资源排重调谐，`apply_plan` 在 profile 切换时增删 owner 定义与缓存，`shutdown_resources` 停止运行时并关闭存储。
- **存储**：`_BaseStore` 统一 `MemoryStore` 与 `SQLiteStore`；有状态主目录时数据库位于 `<state home>/resources/resources.db`，WAL 与 `busy_timeout`。`ephemeral` 只留内存缓存，`session` / `durable` 写 SQLite 并同步缓存；`resource_version` 由 `versions` 表全局单调递增，实例带 `schema_version` 与 `schema_hash` 打戳。写入在单事务内校验、比较版本、分配版本、写行、提交，随后通知 watchers、入队调谐、发总线事件；spec 相同重复写幂等成功且不广播。
- **watch 与跨进程**：`list` 返回按身份排序的快照与当前版本；`watch` 重放 `since` 之后的历史事件并持续送已提交增量，历史保留最近 `RESOURCE_HISTORY_LIMIT` 条（`purge_namespace` 与离开会话时清理对应旧条目，`shutdown` 释放）；`since` 早于保留窗口下界时抛 `ResourceCursorExpired`，调用方须重新 `list` 全量快照并以新版本续订。进程外提交由 `PRAGMA data_version` 检测（读路径与 `RESOURCE_POLL_INTERVAL` 轮询），重新 list 后 diff 出 added / modified / deleted 事件；SQLite 写入以事务内版本比较拒绝跨进程冲突并回 `ResourceConflict`。
- **调谐与动作**：按资源键建 worker，排队去重，运行中再触发标 `rerun` 结束后补跑一次；按定义 `concurrency` 建 kind 信号量；失败以 `RESOURCE_BACKOFF_BASE` / `RESOURCE_BACKOFF_CAP` 指数退避、成功后清零，并记 `ERROR {category: "resource"}`。`request_reconcile` 为已缓存资源排一次调谐，不推进 generation / resourceVersion、不发事件。动作先静态校验 kind、动作名、控制器与输入 schema（静态参数与表单输入合并），再按资源键或 kind 键加锁执行 `on_action`；控制器返回领域结果载荷与受影响资源引用，`None` 为空回执；失败回 `ok=False`、带 `error_code` 的结构化错误回执。删除通知 `on_deleted`，不调谐已删除资源。
- **会话作用域**：`set_session` / `activate_session` 加载活动会话的 `session` 保留行并重调谐，离开时卸载会话内存实例并取消 worker；`purge_namespace` 删除该 namespace 的 session 保留行与 ephemeral 内存实例并广播删除。
- **升级与迁移**：启动加载持久行时按实例 `schema_version` 与当前定义 `version` 判定。非降级行先按当前 schema 校验，通过即保留重打戳，失败按旧版本分组（PEP 440 升序）执行 up 迁移；显式降级（实例版本高于定义版本）进入 down 组（按实例版本降序），对区间 `(定义, 实例]` 的版本目录按 PEP 440 降序、配对的 `<stem>.down.yaml` / `.down.sql` 逆序执行，有 down 待跑时不以前置校验为条件，仅区间无待跑文件时按当前 schema 校验重打戳。每组在同一工作集混合执行 YAML 与 SQL，全组结束按当前 schema 终验一次，通过则单次事务写回打戳并记录已应用文件校验和（`migrations` 表含 `direction` 维度）；失败或缺少配对 down 时整组回滚、原行保持并 quarantine，记 `ERROR {category: "resource"}`。已应用文件校验和变化时报错并跳过。隔离行可交控制器 `migrate` 处理。SQL 迁移在隔离内存 SQLite 库的 `resources` 表上执行，authorizer 屏蔽核心库与其他对象。

### 资源目录 kinds

完整字段、动作与 UI 归属见 `docs/resources-design.md` 的资源目录表。各 kind 的归属与投影：

| 所有者 / 来源 | kinds | 作用域 / 保留 | 控制器与领域权威 |
|:---|:---|:---|:---|
| `coco-agent`（agent-loop） | `Turn`、`Approval`、`ToolCall`、`Change`、`SessionUsage`、`UsageRecord` | `session` / `ephemeral` | 投影控制器读 loop 内存快照写 status；工具数据提供者经 `ToolDisplay` 填充 `ToolCall.status`（纯文本 body 与 syntax）；账本、转写与流式事件仍由会话存储与总线承载 |
| `coco-agent`（目录投影） | `Model`、`Provider`、`Profile`、`Command` | `assembly` / `ephemeral` | `CatalogProjection` 从配置层、`state.yaml`、profile 文件与命令目录投影；动作写配置层或发出驱动事件 |
| `coco-sessions` | `Session` | `assembly` / `ephemeral` | `SessionController` 从会话存储投影并服务 `open` / `new` / `rename` / `delete`；后台压缩更新 `status.compacting` 并发 `sessions.compacting` 事件 |
| `coco-tools` | `Task` | `assembly` / `ephemeral` | 后台任务控制器镜像运行状态并提供 `stop` |
| `coco-skill` | `Skill` | `assembly` / `ephemeral` | `_SkillController` 投影技能目录并提供 `load` / `check` |
| 核心内置（所有者 `core`） | `Notice`、`StatusItem` | `assembly` / `ephemeral` | `NoticeController` / `StatusItemController`；插件与扩展经资源 API 发布通知与状态条目（仅领域字段） |

### UI 呈现与独立进程协议

- 呈现清单属于 UI 发行版：`coco.agent.presentation` 提供共享的视图与动作表以及 UI 侧投影辅助，TUI 清单在 `coco.agent.tui_presentation`（共享表加 TUI 专属的 `ToolCall` inspector 视图）。清单把资源 kind 映射到视图落点、组件、字段绑定、格式、标签、动作文案、色调与键位；`coco-agent` 的渲染器只消费清单的投影结果。
- `coco.agent.front_kernel.FrontKernel(manifest)` 是 UI 侧资源内核：按 runtime 保存定义帧、list 快照与 watch 增量，从资源推导 `ProjectionContext`，用所持清单本地投影 `KernelView`，按 kind 聚合 `items`（runtime 前缀身份），把动作输入 schema 生成通用表单并构造 `ResourceIntent`。`coco.agent.front.FrontHost` 只提供 `ResourceFront`；`_serve` 把 `IntentReply` 交回 UI，领域结果如 `CommandResult` 文本由 UI 决定呈现。
- TUI（`coco.agent.tui` + `tui_render`）从 manifest 投影并渲染 `list`、`form`、`detail`、`bar`、`inline`、`status`、`inspector`、`inbox`。正文按清单格式渲染为 plain / markdown / diff / code；UI 不依赖运行时节点树或能力协商。
- 进程外 UI 经 `RuntimePort` 与 `coco.api.front` 协议帧接入：字段级 `DefinitionFrame`、`ResourceSnapshotFrame`、`ResourceEventFrame`、`IntentFrame`、`IntentReplyFrame` 与 `FrontSnapshot.definitions`；wire 版本在每帧声明，帧只携带普通资源 data 与 UI 无关的动作载荷。UI 按 `resource_version` 游标重连重放，游标早于保留窗口时重新取全量快照。
- UI 本地状态不进入资源存储：草稿、输入历史、搜索过滤、选中行、表单草稿、键位与状态带布局留在 UI 或宿主状态。
- 旧呈现契约已退场：`coco-api` 不再包含任何 UI 节点、视图或能力类型；旧面板与工具视图契约均不存在。

## 配置分层

优先级从低到高，各来源按节合并：同名键两层的值都是映射时合并一层（低层未冲突的键保留），其余冲突取高层值。

| 层 | 位置 |
|:---|:---|
| 全局 | `<config>/config.yaml` |
| 项目 | `.coco/config.yaml`（相对工作树，随仓库走） |

`<config>` 由 `core/paths.py` 解析：Unix 走 XDG 规范（尊重 `XDG_CONFIG_HOME`），macOS 与 Windows 走各自的平台目录。用户侧目录可由 `COCO_CONFIG_HOME` 覆盖，测试与容器据此搬迁而不碰 `$HOME`；项目配置不受影响，它始终相对工作树。`<config>` 下另有 `credentials.yaml`、`keymap.yaml`、`status.yaml` 与 `profiles/*.yaml`，随 `COCO_CONFIG_HOME` 搬迁；`state.yaml` 在状态目录（Unix 为 `~/.local/state/coco/`，`COCO_STATE_HOME` 可覆盖，`COCO_CONFIG_HOME` 显式设置时与之同目录）。`keymap.yaml` 与 `status.yaml` 是前端共享 UI 配置（经 `coco.agent.keymap` 与 `coco.agent.statusbar` 读取，不属于插件配置节）；其余 `config.yaml` 及插件节遵守下方声明式配置规则。

核心的节各自对应一个 `msgspec.Struct`，合并后一次性 `msgspec.convert`：错误带字段路径，一次报完；声明过的插件节在求解末步过各自的声明，见「声明式配置」。结构一律 `frozen=True`，配置因此天然是只读快照。

核心自己的节是 `core` 与 `profiles`。`core.profile` 指定装配的 profile；`journal` 控制机器级事件日志——`enabled` 默认关，`path` 缺省为状态主目录（Unix 为 `~/.local/state/coco/`，`COCO_STATE_HOME` 可覆盖）的 `events.jsonl`，启用时由运行时在自己的装配作用域内持有这个通配订阅，先于所有插件，从第一个事件起全量入账，每行显式 LF 追加并 flush。`profiles` 按 profile 名存放该装配独有的覆盖节，只在运行那个 profile 时生效，在层级链里的位置见「Profile」。

**已知节里的未知键报错，未知的顶层节放行。** 前者是拼写错误（`core: {profle: fast}` 当场失败），后者是插件自己的命名空间，原样收进 `plugin_config`——核心不认识插件的字段。插件经 `ctx.config()` 只读到自己那一节（按插件 key 命名空间）：声明过的插件拿到按声明转换的冻结实例，未声明的拿到原样表，见「声明式配置」。`ctx.plugin` 就是它在 profile 里的名字。

## 声明式配置

配置与数据各只有一条收束路径，插件永不自读配置、永不自寻址存储。配置一条路：插件在类上声明 `config_spec`（`Section` struct，与 `provides` 同列）→ core 读取分层文件（含 import 拆解）→ `solve` 末步按声明逐节校验（一个 `ConfigError` 点名所有坏插件与 `$.field` 路径）→ `config(Spec)` 分发已转换的 frozen 实例；未声明 `config_spec` 的插件保持节原样透传（裸 `ctx.config()` 返回裸表），第三方渐进采纳。声明不合法（spec 非 Struct 子类）是 plan 期 `ContractViolation`，点名插件——声明坏了，操作者配置救不了。数据一条路：插件在类上声明 `stores`（`StoreSlot(name, kind)`，`kind` 选 home）→ core 在 setup 期授予 `<state|data home>/<插件键>/<name>/` 并创建目录 → 插件只写 core 给的目录（`ctx.store(name)`）。未声明的名字是 `ContractViolation`（"plugin 'x' asked for store 'y' but declares none"）——core 不为未注册的数据提供存储。两个门都在 setup 门外拒绝。core 自己的数据同一律：journal 落 state home，受 `core.journal` 开关。

**一门一插件。** 声明过的插件只能经 `ctx.config(Spec)` 读冻结实例：裸 `ctx.config()` 对它抛 `ContractViolation`（裸读会绕过声明的类型），指名一个它未声明的 struct 同样拒绝。转换跑两处：solve 末步一次，`RealContext` 构造与 reload 各一次（reload 先算后换），`ctx.config(Spec)` 分发的实例是已经算好的。

**配置主目录的读门。** `ctx.config_home()` 返回操作者的配置根（`COCO_CONFIG_HOME` 环境变量 > 平台默认；config.yaml 正是在这里被发现，所以它自己的位置不参与这条链——否则是循环依赖）——插件定位部署级的全局文件（如 instruction 的全局 `AGENTS.md` 与 `instruction/` 目录）走这个门；插件自己的状态文件仍建在 `ctx.state_home()`。这是读门，不是存储授权：写仍然只有 `ctx.store(name)` 一条路。

**字段注册规约。** 每个字段陈述四件事：键名（=字段名）、类型与约束（注解）、默认值（=生效值；没有「缺席即另一语义」的字段）、说明（struct docstring）。字段八类：布尔（精确 `bool`，永不冒充数字）；整数浮点（`Annotated` + `Meta` 值域）；枚举（`Literal`）；文本；路径（文本：`~` expanduser，相对基准在字段说明写明，空 = 默认位置）；凭据名（`credentials.yaml` 条目名，经 `ctx.secret` 读，本体不进配置）；列表与自由映射；嵌套 `Section`。禁则：字段不读环境变量（装运的 legacy 例外在字段说明注明，如 `BRAVE_API_KEY`）；未知键拒绝；`strict=False` 保留数字字符串转换（`"3"` → `3`）。

**静默半工作改为具名报错。** 值不合声明类型是 `ConfigError`，点名插件与 `$.field`，求解一次报完。实锤：trace 的 `enabled: "false"` 曾因「非 `False` 即视为开」让带引号的值表示开启；sessions 的 `location: mars` 曾静默回落 `user`。数字字符串的宽松转换保留。

**目录内容。** `core.paths.state` / `core.paths.data` 声明化（`PathsConfig`）。优先级 env > config > 默认：`COCO_STATE_HOME` / `COCO_DATA_HOME` 压过配置，配置压过平台目录（Unix 为 `~/.local/state/coco` 与 `~/.local/share/coco`）；显式 `COCO_CONFIG_HOME` 让 state home 随配置同目录，这是默认而非杠杆。config home 本身是鸡蛋边界——声明它的文件要经它才找得到——所以 `COCO_CONFIG_HOME` 保持 env-only；项目配置不随任何杠杆移动，始终相对工作树。

**import 拆解。** 顶层 `import:` 列表把一份配置拆成多份：条目相对当前文件；glob 条目按文件名排序展开，无匹配即空；普通条目必须存在；绝对路径、Windows 盘符（`C:\...` 或 `C:foo`）、UNC 共享与前导反斜杠等 anchor 形式在任意宿主上一律拒绝；glob 展开遇到 `NotImplementedError` 转为 `ConfigError`。递归读取，环 = `ConfigError` 点名链路；主文件自身的键压过全部 import，import 列表后者覆盖前者；拆出的片与主文件走同一条校验路。`import` 键是读取指令，不进合并结果：

```yaml
# ~/.config/coco/config.yaml
import:
  - config.d/*.yaml
core:
  profile: agent
```

**存储授权。** `StoreSlot` 是请求而非地址：`name` 是插件命名空间下的一个裸目录名（空、`.`、`..`、带分隔符的名字在构造时拒绝——它能寻址到别人名下），`kind` 选 home。`ctx.store(name)` 返回 `<home>/<插件键>/<name>/`，目录由 core 在授予时创建；home 每次调用按当前配置解析，reload 搬走 `core.paths` 即搬走下一次授予。装运的迁移是一次性的：history 与 sessions 授权前的旧落点在首个 setup 迁入授予目录，从不覆盖已存在的文件，迁移后列表与恢复照常。重定位是声明内的例外：`sessions.location: project`（`.coco/sessions`，随仓库走）与插件自己节的路径字段（`history.path`、`trace.path`）；trace 的操作者指定路径是具名例外——它是操作者点的文件，不走 store。

**呈现。** `coco explain <plugin>` 打印一个插件的声明定义：docstring、FIELDS 表（名字 / 类型 / 默认 / 约束）与 SET 当前值，SET 的每个键标注胜出层——`(profiles:<name>)` 的独有覆盖、`(config)` 的全局节、`(profile:<name>)` 的携带节；未设的键不上 SET，默认生效；没有任何键被设时打印 `(none -- defaults apply)`；坏节先打印定义再红字报错，退出码 2；未声明节打印一行透传说明。`explain core` 渲染 core 自己的节，SET 只列偏离默认的字段，不带链标注。`coco doctor` 逐 profile 求解——携带节、全局节、独有覆盖、独有绑定与声明校验在同一条链上——坏节以 `<profile>: FAIL —` 红字点名；随后探测物理侧：state / data home 各做一次 mkdir（`<label> home <path>: ok` 暗色，失败红字计入退出码 1），provider 声明的 secret 对照 credentials.yaml 在场检查，缺失以 `secret 'x' is not set (coco secret set x)` 黄字警告、不改变退出码，坏掉的 provider 表或凭据文件照常 FAIL；全程不探网络。

## Profile

Profile 是数据：一列插件名加上它携带的配置节。它**从不 import 插件类**，所以分不出内置与第三方，两者也就没有差别。哪个实现被选用不是 Profile 的决定——`select` 映射在配置层。列表顺序也是 Profile 的决定：依赖合法时，插件按列表顺序 setup（`coco explain` 显示的 order 就是它）。

Profile 文件用 `plugins` 键列出插件名，其余每个顶层键都是一份携带节——该装配最低的配置层（值必须是映射，否则 `ConfigError` 点名 profile 与键）。每个插件实际读到的表按层级合出，低到高：struct 字段默认 < profile 携带节 < config.yaml 全局节 < `profiles.<name>` 独有覆盖，覆盖只在运行那个 profile 时生效。`profiles:` 是核心节，住 config.yaml；覆盖里的插件键必须是该 profile 装的插件，`profiles:` 下的每个名字必须能解析到已注册的 profile，两者都在规划期具名报错。合并由 `plugin_tables` 一次完成，产物随 `Plan.plugin_config` 分发——`RealContext` 的构造与 reload、`ctx.plugin_tables()`（模型目录、前端标签、驱动解析与 `/config`）与 `explain` 的 SET 标注读的是同一张表。携带节与全局节走同一套声明校验，谁设的都一样拦。

插件可以显式声明 `exclusive_profiles`（类属性，与 `provides` 同列）把自己绑到指定的 profile 名单：名单外的 profile 装配它，规划期即失败，点名插件与两个 profile——`plugin 'x' is exclusive to profile 'code'; profile 'agent' cannot install it`（名单有多个名字时用复数）。声明非元组是 `ContractViolation`。`registry.profile(name)` 读整份文件（`ProfileDefinition(plugins, carried)`），`plugin_names` 保持只取清单的旧路径。

目录来源，用户优先：`<config>/profiles/`，然后 `core.profile_paths` 显式引入的额外目录（相对 config home 或绝对、`~` 展开，按声明序），然后随包分发的 `coco.profiles` 数据包（可为空——纯核心构建可以一个 Profile 都不带），最后 `coco.profile_packages` 入口点。同名时高处覆盖低处。

**动态切换。** 宿主运行时支持在不重启进程的前提下切换 profile：`run_session` 为 `RealContext` 绑定切换回调，驱动在插件 setup 之外调用 `await ctx.switch_profile(name)`；回调按原 `AssemblyRequest` 的项目、sources、profile_files 与 runtime_id 重新加载配置并求解新 `Plan`（配置或规划错误在触碰任何 live 插件前抛出，旧装配保持原样），再交给 `Assembler.switch_plan(plan, config)` 应用。`Assembler.switch_plan` 保持同一 `RealContext`、事件总线与任务组：同 key、同插件类且该插件有效配置节不变（按 `plan.plugin_config` 比较）的插件保留运行中的实例、注册、订阅、任务与内存状态；被移除或类/配置改变的插件按旧顺序逆序 teardown 并 dispose；新增插件按新求解顺序 setup；随后按新 profile 顺序重挂 hook 对象（pluggy 后注册先调用），并替换 Context 的 plan/config 快照（`ctx.profile` 返回新名字，之后的 `reload()` 按新 profile 读携带节）。新增插件 setup 失败时，已 setup 的新插件回滚，旧 plan/config 快照恢复，被移除的旧插件按旧顺序重建并重新 setup，然后抛出 `PluginSetupError`；清理与恢复中的问题并入错误消息。`Context` 契约同时声明 `can_switch_profile()` 与 `switch_profile(name)`：`run_session` 默认绑定切换回调（`switch_profiles=True`），宿主运行时（`LocalRuntimeHost`、进程 daemon 的 `LocalRuntimePort`）的 `Profile` 资源 `select` 动作与驱动的 `/profile <name>` 命令都走 `await ctx.switch_profile(name)`，成功后才写 `core.profile` 并刷新目录投影，规划或 setup 失败报错且不改配置、保留旧装配；终端 CLI 的 `_run` 传 `switch_profiles=False`，上下文没有切换回调，`Profile` 资源 `select` 发 `agent.profile.selected` 事件、`/profile <name>` 抛 `_ProfileRestart`，由 `_launch` 重解进程。宿主运行时里驱动在每次读到输入前重新解析按 profile 提供的服务（`Loop`、`Sessions`、`ReviewGuard`、命令与驱动通道），被移除或替换的插件实例不再被调用；没有 agent loop 的 profile 上普通消息报 `no agent loop in this profile`，没有 sessions 的 profile 不落盘。

## 求解

`resolve.solve(names, discovered, config, profile, plugin_config)` 产出 `Plan(order, selected, profile, plugin_config)`。纯静态，不执行任何 `setup`。

任一失败即启动失败，并列出缺失名与可用名：

| 失败 | 例 |
|:---|:---|
| Profile 里的名字未被发现 | `profile names plugin 'x', which was not discovered` |
| 硬 `requires` 无提供者 | `plugin 'l' requires SomeProtocol, which nothing provides` |
| `select` 指名的实现不存在或指空 | `select SomeProtocol = 'nope' has no provider` |
| `select` 指名的能力没有任何提供者 | `select NoSuchProtocol = 'x' names no capability` |
| 同一实现名被两个插件提供 | `implementation 'l' is claimed by both …` |
| `requires` 成环 | `dependency cycle among: …` |
| 声明的配置节校验失败 | ``plugin 'x' configuration failed validation: Expected `int`, got `str` - at `$.keep` `` |
| `profiles.<name>` 覆盖了未安装的插件 | `profile 'x' overrides plugin 'y', which it does not install` |
| `profiles:` 下的名字未注册 | `profile 'ghost' does not exist; available: …` |
| 独有绑定名单外的 profile 装配了插件 | `plugin 'x' is exclusive to profile 'code'; profile 'agent' cannot install it` |

空插件列表不属于任何一类——`Plan(order=())` **是成功的结果**。校验器是用来拦写错的，不是用来拦空集的。

`select` 只为一件事兜底：某个能力只有一个实现时自动选中它，因为别无选择。多个实现且没有条目时能力保持未选，调用方按名字选择；`ctx.select(Cap)` 在无默认时抛出 `CapabilityNotFound`，信息列出可用的实现名。

## provider 契约

`Model.complete(..., on_delta=...)` 的流式由调用方开启：传入 sink 时适配器发流式请求，按模型产生的顺序对每条非空 `Delta` 调用一次；sink 是单一有序通道，`Delta.kind`（`DeltaKind.TEXT` / `DeltaKind.REASONING`）区分正文与思考。回调在调用方的任务上同步执行（事件循环线程），必须快速返回，它抛出的异常原样上抛、不包装成 `ProviderError`。reasoning 只用于展示，从不进入适配器返回的 `Message`，也可能完全缺失；返回的 `Message` 始终是权威回复（循环随后把思考经 coalescer 的累积落进 `reply.reasoning`；会话插件把全文写进 `{id}.reasoning.jsonl` 侧车，消息行只留 `reasoning_chars`）。不传 sink 时走非流式请求，回复整段返回。新增的关键字参数对现有 `Model` 实现是破坏性变更：`complete` 必须接受 `on_delta`，仓库内适配器已同步更新。适配器使用异步 SDK 客户端（`AsyncOpenAI` / `AsyncAnthropic`）。

消息内容是 `str | tuple[TextPart | ImagePart, ...]`：纯文本生产者仍写裸字符串，带图回合写部件元组，文本部件在前。`Message.text` 取纯文本，`Message.images` 取图片部件；只有 user 消息可以携带图片。适配器按各自线格式展开部件：Anthropic 用 `image` 块（base64 `source`），Chat Completions 用 `image_url` 部件（data URI），Responses API 用 `input_image`（data URI，`detail: auto`）。provider 失败统一携带状态契约：SDK 给的 HTTP 状态码落在 `ProviderError.status`，归一化原因落在 `ProviderError.reason`（429→`rate_limited`、401/403→`auth`、5xx→`server`）；只有拿不到状态码时适配器才从报文里识别限流原因，core 与 driver 一律按该契约匹配。assistant 消息出现图片部件是契约误用，适配器抛 `ProviderError`；工具结果仍以字符串回传。模型可在 `meta.capabilities` 里声明 `vision`；选中模型声明了能力列表却不含它时，驱动在发送带图回合前提示一行，不阻断请求，未声明时不提示。

## chat 驱动

`coco agent`（TUI）与 `coco chat`（print）共用同一驱动，各自加载一次配置，会话不重启。装配时把 profile 未列出的已安装 `Model` 适配器全部注入，`/model` 因此能在会话内切到任意已配置模型；`ChatUI` 也以驱动注入的方式加入同一装配，`agent` 注入要求终端的子类、`chat` 注入只走行模式的子类。profile 本身是装配，切换它必须重解插件图：裸 `/profile` 由终端前端按名打开 `Profile` 资源的 overlay 视图，选中行经 `select` 动作成为 `ResourceIntent`；终端 CLI 以 `switch_profiles=False` 运行，控制器没有切换回调，于是发出 `agent.profile.selected` 事件由前端宿主转成 `/profile <name>` 发给驱动，`/profile <name>` 行把 `core.profile` 写回用户配置，进程以该 profile 重启并恢复当前会话（`os.execvp` 失败时回退到 `subprocess.run` 运行重启命令并保留其退出码），命令行里的旧 `--profile` 被替换，其他旗标保留；宿主运行时（进程 daemon）有切换回调，`Profile` 的 `select` 与 `/profile <name>` 都原地切换并更新 `core.profile`，不再重启进程。行模式把 stdout 留给回复正文：`model -> ...`、通知、工具轨迹与审查报告全部写 stderr，因此 `coco chat > out` 只有回答。`chat` 与 `agent` 的 `--model <provider>/<model>` 在装配前解析，仅本次生效、不写 `state.yaml`；同一选择也可由 `COCO_MODEL` 环境变量给出，`--model` 优先——配合三个 home 环境变量，并行的 `agent` / `chat` 进程可以各用各的模型、配置与状态，互不干扰。`chat --ephemeral` 让驱动不选 `Sessions`，会话只存在于进程内，不读也不写存储（与 `--resume` 互斥）。

输入行里的图片附件由聊天前端经 `coco.agent.attachments` 解析：`@path` 显式声明，含路径分隔符的裸 token 在解析为支持的图片文件时附带，文本原样保留；类型按魔数识别（PNG/JPEG/GIF/WebP），单图 5 MiB、每条最多 8 张且合计 20 MiB，斜杠命令不解析。Windows 路径解析接受盘符、UNC、反斜杠与引号；剪贴板取图在 Windows 用 `powershell -STA` 的 WinForms 把图片以 PNG 写到 stdout，POSIX 依次探测 `wl-paste`、`xclip`、`pngpaste`；读取经 reader thread 与 deadline 排空管道（不用 `select` 读 pipe），超过 5 MiB 即终止，所有失败统一为 `AttachmentError`。粘贴文件以内容哈希命名写入：Windows 在 `%LOCALAPPDATA%\coco-paste`（回退系统临时目录，0700 best-effort，隔离依赖 profile ACL），POSIX 在每用户 0700 目录，写图片文件使用 `O_BINARY`。

模型目录在 `coco.agent.catalogue`：`provider` 节严格解析为 `provider/model` 选择项与对应的 `ModelSpec`。provider 键与模型条目的键都是封闭集，未知键、缺 `id` 的模型条目都在读取时报错。模型条目的键是 `id`、端点覆盖 `url`/`secret`/`headers`/`timeout`/`extra_body`、请求参数表 `params`、自由元数据 `meta`、故障注入档位 `failure_tiers` 与可选提示词缓存策略 `cache`（`enabled`、`ttl`、`retention`、`key`；缺省关闭，关闭时请求体不变）：端点覆盖写了就替换 provider 级值、没写就继承；`params` 原样透传给 SDK 且拒绝适配器自管的缓存键（`cache_control`/`prompt_cache_key`/`prompt_cache_retention`）；`openai-responses` 适配器在缺少 `max_output_tokens` 时把 `params.max_tokens` 归一为 `max_output_tokens`，两者同时出现则拒绝；`meta` 从不发给 API，由 `ModelChoice.meta` 携带；缓存策略使能时 Anthropic 在 system、最后一个工具定义与末尾消息块上打 `cache_control` 断点并把 `cache_read_input_tokens`/`cache_creation_input_tokens` 带入 `Message.usage`，OpenAI 适配器转发 `prompt_cache_key`/`prompt_cache_retention` 并把 `cached_tokens` 归一化为 `cache_read_input_tokens`（`input_tokens` 的子集）。`failure_tiers` 是 `FailureTier` 列表，字段为 `mode`（`rate_limit`/`server_error`/`timeout`/`empty_reply`/`truncated_stream`）、`after`（调用多少次后生效）、`every`（生效后每 N 次触发）、`count`（触发次数，0 表示不解除）、`status`（HTTP 模式的覆盖状态码，0 用模式默认值）与 `seconds`（timeout 模式的等待秒数）；`ModelSpec.failure_tiers` 只携带声明，注入由适配器或包装器执行：随附适配器在每次 SDK 调用前经 `coco.api.provider.FailureInjector` 按模型与端点计数，`rate_limit`/`server_error` 抛带归因原因与状态码（`status` 覆盖或模式默认 429/500）的 `ProviderError`，`timeout` 等待 `seconds` 后抛 `ProviderError`，`empty_reply` 返回空回复，`truncated_stream` 返回 `finish_reason="length"` 的部分回复；注入的失败不触网。驱动按选择项的 `type` 取适配器，把 `spec` 传给一次调用。

```yaml
provider:
  glm:
    type: openai
    secret: glm_api_key
    url: https://open.bigmodel.cn/api/paas/v4
    model:
      glm-5.3:
        id: glm-4.5
        params:
          max_tokens: 8192
          temperature: 0.2
        meta:
          context_window: 128000
          display_name: GLM 5.3
      faulted:
        id: glm-4.5-air
        url: http://127.0.0.1:3001/v1
        timeout: 300
        failure_tiers:
          - {mode: rate_limit, after: 2, count: 1}
          - {mode: timeout, after: 5, seconds: 90}
```

TUI 的 `write_file`/`edit_file` 完成时把补丁记入本轮变更：右侧出现变更栏（`changes this turn` 标题下按首次修改顺序堆叠卡片，每张卡带路径、动词与 +/- 计数，补丁以 diff 语法高亮），同时发一条通知（`✎ wrote path (+a -r) — /changes`）；`ctrl+g` 或 `/changes` 隐藏/显示变更栏，点击卡片折叠或展开补丁，点击通知直接显示变更栏。工具插件在同一轮的回调里通过 `turn_notes` 把本轮改动的文件与 +/- 计数作为一次性提示回传给模型，不改写会话历史。

裸 `/model` 由终端前端按 kind 打开 `Model` 资源的 `overlay` 列表视图；目录投影控制器从配置层同步 `Model` / `Provider` / `Profile` / `Command` 资源，投影上下文按 `Session.status.model` 标出当前项。行选择经 `select` 动作成为 `ResourceIntent`；`add model` / `add provider` 动作的输入 schema 由 `FrontKernel.action_form` 投影为通用 `form` 视图，前端以模态或在输入卡内渲染，校验失败时控制器抛 `ActionRejected`，前端的回执错误在原地重渲染并保留草稿。保存写入拥有该 provider 的配置层（用户配置或项目 `.coco/config.yaml`），不写凭据值，`secret` 只是凭据条目名；成功后控制器发 `agent.model.selected` 事件，前端宿主把它转成 `/model provider/model` 发给驱动。

UI 的消费模型一致：UI 用自己的呈现清单从普通资源字段本地投影，资源语义在所属插件的控制器。共享 `FrontHost` 只提供 `ResourceFront`，`FrontKernel` 把选中行、按钮与表单提交构造成 `ResourceIntent`，经 `Bridge.resource_intent` 送入 `ctx.apply_resource_intent`，回执经 `show_intent_reply` 回到 UI 线程；结构化错误留在表单，领域结果由 UI 决定呈现。会话与 profile 选择、命令面板与 `Task` 停止都走同一组视图加意图路径。

`state.yaml` 与 `config.yaml` 同目录，`chat.model` 记住上次选择：启动时仍能解析就恢复；选择已不存在则清除并打开菜单；目录无法解析时报错并保留状态。`keymap.yaml` 也在此目录：按动作名覆盖终端前端的键位，未知动作与非法值在启动时报告并忽略，文件缺失即默认值。

`/config` 渲染生效的合并配置快照：`core`（profile）与 `select`（能力到实现的映射）取自当前 app config，插件节取自装配的合并 `ctx.plugin_tables()`，逐项列出，空节省略。显示的是配置文件所述的值；某节省略的键由插件的默认值生效。参数被忽略，总是输出整份快照。

`/model <provider>/<model>` 与 `/reload` 都先调用 `RealContext.reload()`：重读配置并丢弃凭据缓存，装配与求解结果保留。`/reload` 后当前选择仍能解析就继续使用；选择已不存在则清除；目录无法解析则报告错误并保留选择与状态。会话、记录与装配在切换前后延续。

一次回合里每次模型调用都流式：循环按 kind 分别缓冲 sink 的分片，切换 kind 时先冲刷旧缓冲，因此 provider 先发思考时 `ASSISTANT_REASONING` 排在 `ASSISTANT_DELTA` 之前；同 kind 的缓冲按 64 字符或 100ms 合并，各 kind 的第一片立即发出。调用结束发一次 `ASSISTANT_FINISHED`，携带权威回复；调用失败或取消时该回复为空串，前端据此关闭实时块。`TURN_FINISHED` 带本回合的 `{"reply"}`，回合被 provider 错误中止时另带 `{"error"}` 类别，并同时发一条 `ERROR` 事件携带错误全文。TUI 把思考显示为暗色文本块、正文分片追加到实时块并在 `ASSISTANT_FINISHED` 定稿，`RETRY` 作为尝试边界让实时块清空重新开始；行模式不写正文分片，只在 `ASSISTANT_FINISHED` 写出权威回复，被丢弃的尝试不落 stdout。工具轨迹由资源层呈现：工具呈现提供者经中性 `ToolDisplay` 给出标题、元信息、纯文本正文与 syntax，投影控制器写入 `ToolCall.status`，UI 自己的清单决定按 plain / markdown / diff / code 渲染；无呈现提供者的工具回退到通用行，台账与导出永远携带原始结果文本。

提交无工具回复之前，循环把它交给最终答案验收门（`coco.api.hooks.FinishSpec.review_finish`）：非空纠正文本令该回复不落账本，文本作为只随下一次调用发出的提示，预算为 `finish_retries`（每个已提交工具轮重新武装，`0` 关闭验收门）；实现抛错时记一条 `category: finish_gate` 的 `ERROR` 并接受回复（fail-open）。轮数预算耗尽或守卫停止后的收尾回合，其回复以 `closing=True` 交给验收门：打回时回复不落账本，回合落在 marker（`(round limit reached)` 或 `(work guard stopped)`），记一条 `ROLLBACK {reason: review_rejected}`，无修复轮；`finish_retries: 0` 连收尾咨询一并跳过。`TURN_STARTED` 的 detail 带 `{"session", "model"}`；`GUARD` 的 detail 另带截至该快照各次模型调用（含被丢弃的尝试）累计的 `input_tokens` / `output_tokens`（含缓存计量时另带 `cache_read_input_tokens`/`cache_creation_input_tokens`），收尾回合在最后一次快照之后、其计量随该次提交的 `ASSISTANT_FINISHED`。

`coco-agent` 的 `plan-loop` 插件把循环的阀门组合成固定状态机：启用后每个用户回合从 plan 开始（`plan: false` 时从 execute 开始），一个回合走 `PLAN → EXECUTE → REVIEW`。plan 阶段由 `turn_notes` 注入只读要求，`review_tool` 拒绝非只读工具、`command_rule` 拒绝静态规则未放行的 shell 命令；第一条无工具回复须是一个 ```yaml 围栏，schema 为 `goal`、可选 `requirements`、有序 `steps`（id 唯一、`depends_on` 只引用更早步骤、`files`、`deliverable`、`check`）与可选 `acceptance`（`check`、`artifact` 加 `max_bytes`；同一 artifact 的多条条目取最小的 `max_bytes`，与条目顺序无关）。解析失败或超长回复返回一次带 schema 的格式纠正；合法计划写成规范 YAML 以显式 LF 存入 `<plan_dir>/<session>.md`。`approval: auto` 用验收门纠正把计划送进同回合执行，`approval: manual` 提交计划并等待 `/execute`。执行阶段的无工具回复交给受控复核循环（`complete_with_policy`、非流式，`review_tool_rounds` 限定模型调用、最后一次无工具必须给报告）：复核前插件维护工作日志（与 `review_tools` 无关）——计划里的 deliverable/files/acceptance artifact 与本轮写过的路径逐项用 Python `Path.stat()` 实测 exists/size（只有 regular file 算存在，目录视同 missing；stat 失败保持 unknown；只读工具只取内容头，读工具 schema 声明了 `force` 时以 `force: true` 读全文，避免重复读摘要行），计划 step 与 acceptance 的 check 经静态放行的命令工具原样执行并从结果头部（`stdout:`/`stderr:` 之前）解析 `exit <n>`（stdout 内打印的 exit 行不算，无头部 exit 行为 unknown），模型自己的 `run_command` 作为参考记录；复核器用同一组只读工具与静态 allow 命令检查实际产物，回复固定 JSON 报告（`verdict`、`requirements`、`steps`、`artifacts`、`checks`、`gaps`）。报告与工作日志确定性交叉核对：实测 size/exit 覆盖报告值，缺失的 requirement/step/artifact/check 条目按计划与实测补齐（缺条目即 gap，报告出现计划没有的 id 视为坏报告），报告声称 pass 而必需产物缺失/超限/未测量、必需检查失败/未跑或任一步骤非 done 时强制 gaps；无法完成的步骤报 `blocked` 并计 gap。gaps 在 `review_rounds` 内回到 plan，下一次调用写覆盖 gaps 的新计划并重新捕获；预算耗尽时回复提交、gaps 记录在事件里。复核失败、末次调用仍要工具时 fail-open；报告解析失败也 fail-open，除非工作日志已经实测到失败点——此时实测单独强制 gaps，事件带 `unparsed: true`；工具调用预算耗尽回一条拒绝文本继续；每个复核工具尝试计 `review_tool_calls`、结果按 `review_tool_chars` 裁剪；`review_tools: false` 让复核模型退回单次无工具调用（工作日志仍实测、检查仍运行）。复核只执行只读工具与静态 allow 命令，不经过门槛、`ToolReviewSpec` 与 `CommandRuleSpec`，并拒绝 `background: true`；复核调用与工具执行不进回合快照。每个收尾（含空回复/不可用回复）以 `closing=True` 复核：plan/pending 阶段记 `verdict: skipped`、不把收尾回复捕获为计划；execute 阶段的 gaps 直接拒绝收尾（回复不落账本、落 marker），不占 `review_used`。新的用户回合重置到 plan 并清空计划与复核预算，`pending` 计划跨回合保留到 `/execute` 或新计划捕获；`/execute` 的批准与 `plan: false` 下显式 `/plan` 各跨一个人回合生效。事件：`plan-loop.phase` 带 `{session, phase, from, to, reason}`；`plan-loop.worklog` 带 `{session, artifacts, checks, failed}`；`plan-loop.review` 带 `verdict`（`pass|gaps|error|skipped`）及成功时的 `steps_done/total`、`artifacts_pass/total`、`checks_pass/total`、`gaps`，另带 `tool_calls`、非收尾的 `round`、收尾的 `closing: true`，以及报告解析失败但实测强制 verdict 时的 `unparsed: true`；每次复核模型请求前记 `plan-loop.review_call`（`{session, call, calls, tools}`），供监督驱动识别在途调用；每条计划检查命令执行前记 `plan-loop.check_call`（`{session, id, source}`），该命令不经过循环的工具管线；每个复核工具尝试一条 `plan-loop.review_tool`；计划或报告被拒记 `plan-loop.error`。插件不实现 `Loop`、不改 `select`，禁用时不注册任何钩子。限制：plan 阶段只是工作流约束，静态 allow 命令与误标 `read_only` 的工具仍可穿过；`agent-loop.finish_retries` 必须覆盖 plan 与 review 两段预算（设置期校验，auto `2 + 2*review_rounds`、manual `1 + 2*review_rounds`、`review: false` 时 auto 2 / manual 1、`plan: false` 时 `review_rounds`；不足或与 `strict_final_answer` 同开时拒绝装配）。

会话持久化由 `sessions` 插件（能力 `Sessions`，发行版 `coco-sessions`）与驱动协作完成，核心不知道会话。每个会话是存储目录里的一个 `{id}.jsonl`，JSONL 回合日志，行序即历史（每行显式 LF 追加）：`begin` 行在 `begin()` 时立即落盘预留 id（只有 begin 行的文件在列表与恢复中不可见，即占位语义）；`turn_done` 单次 `write` 追加一行——默认落 `turn` 行（只携带本回合新增的消息，落盘 O(回合)）；折叠由调用方显式声明（`turn_done(session, compact=True)`，`/compact` 路径如此），落 `compact` 行（payload 重置累计），折叠结果不必短于原列表；未声明的缩短列表同样落 `compact` 行——重置累计是唯一不让游标倒退的落法。读侧逐行折叠：turn 累加、compact 重置、撕裂或坏行跳过；`updated` 取最后一行的戳；标题由折叠结果的首条 user 消息截断自算，不在盘上存标题。消息级时间戳随行携带（短键 `ts`，未盖章则省略），fold 还原回 `Message.timestamp`；模型的思考单独落盘：全文追加进 `{id}.reasoning.jsonl`（按调用一行 `{seq, ts, call, text}`），消息行只留 `reasoning_chars`，读侧经 `SessionStore.reasoning()` 取全文，账本不携带思考正文；旧格式会话的内联 `reasoning` 仍照原样读取。带图回合在消息内写入内容部件：文本部件原样，图片部件只存 `media_type`、`name` 与 `ref`；图片字节落在 `assets/{id}/{sha256}.{ext}`，同会话按内容去重，临时文件加原子改名落盘，且先于行追加。读侧只在恢复会话时把 `ref` 回读成 base64 `data`，列表、标题与计数器只做结构折叠、不碰资源目录；资源缺失、`ref` 非法或文件改名导致目录对不上时，该部件降级为 `[image missing: name]` 文本，会话照常打开。`keep` 裁剪会话时一并删除其资源目录。目录可配：顶层 `sessions` 节（声明的 `SessionsConfig`，`coco explain sessions` 渲染）。`location` 是 `user`——默认，落 core 授予的存储槽 `<data home>/sessions/sessions/`（插件键，再槽名；`COCO_DATA_HOME` 可搬迁）——或 `project`（`.coco/sessions`，随仓库走）；授权前旧落点（`<data home>/sessions/` 一级）的转录、思考侧车与 `assets/` 树在首个 setup 迁入授予目录，从不覆盖已存在的文件；`keep` 滚动留存最近 N 个会话（默认 20，`0` 不裁剪，当前会话永不裁）。装配里没有该插件时，驱动静默退化为不持久化。

三个恢复入口：`coco chat` 默认续上次的会话；`coco agent` 默认新建，只有 `--resume` 才载入存储（`--new` 对两者都强制开新）；`--resume <id前缀>` 按前缀恢复，前缀必须唯一命中，零匹配或多匹配都只报告原因并开新会话；会话内 `/new` 开新会话（等同于 `Session` overlay 视图的 kind 级 `new` 动作：存储预留新 id、记录区清空、报告 `new session <id>`），`/sessions` 热切换。恢复时驱动报告 `resumed <id> — <标题>`，标题取自存储，不做二次推导。`/sessions` 无参：终端前端按 kind 打开 `Session` 资源的 `overlay` 视图，行模式打印编号列表；`/sessions <前缀>` 载入并重绑驱动侧会话、前端重放记录、报告 `switched to <id>`；`/sessions new` 开新会话并清空记录区。持久化挂在每回合的 `finally` 上：发完即退的半回合与被打断后修复过的回合一样落盘。

会话上下文修改扩展点在 `coco.api.hooks.SessionSpec`。`session_context(messages, model, spec, trigger, budget)` 原为 `/compact` 专用，现已扩展为感知触发原因的契约：`trigger` 取 `manual`（显式 `/compact`）、`pressure`（循环在模型调用前的 token 估算越过压力线）或 `overflow`（provider 因超上下文失败、准备重试一次）；`budget` 是压力触发下折叠结果应装入的 prompt token 上限（`context_window - reserve`），手动触发为 `None`。实现是 async 的，pluggy 把各实现的协程一次性交给调用方，按交付顺序逐个 await，第一个非 None 的回答就是替换列表；`None` 婉拒（上下文不变），实现抛错则向上传播——驱动只上报 `ProviderError`，其余异常与回合失败同路径展开，失败与婉拒是两种结局。`trigger` 与 `budget` 在 hookspec 里不设默认值（与 `review_finish` 的 `closing` 同理，pluggy 不投递带默认值的 hookspec 参数）；只声明 `(messages, model, spec)` 的旧实现照常注册、照常被调用，完全兼容。`SessionSpec.session_reserve()` 是配套的同步 hookspec：策略申报它希望模型上下文窗口之下保留多少 token 余量（`None` 婉拒，循环取各实现的最大值，无人申报时为 0）；自动折叠关闭的策略返回 `None`，因此默认不产生自动触发。装运实现是 `coco-compaction` 发行版（插件 `compaction`，在其 `setup` 里注册 hookspec 与实现）：配置 `compaction: {keep_turns: 2, auto: false, reserve_tokens: 8192}`——`keep_turns` 是摘要后原样保留的最近用户回合数；`auto` 默认关闭，关闭时 pressure/overflow 触发一律婉拒、`session_reserve` 返回 `None`，手动 `/compact` 始终按 `keep_turns` 折叠；开启后 `reserve_tokens` 经 `session_reserve` 发布，压力触发与其他自动触发在预算约束下折叠：先按 `keep_turns` 切，若摘要加保留尾段仍估算超预算，再把整段会话折叠成仅摘要，使结果装入预算。重复折叠时，上一次的 `[conversation summary]` 作为输入参与下一次摘要（且不计作 `keep_turns` 的用户回合），累计状态不丢失。钩子直接 await 模型调用，摘要以 delta 事件流式过总线，每次摘要调用收尾发一条空回复的 `ASSISTANT_FINISHED` 关闭前端活动块；provider 失败向上抛出，由调用方上报。压缩是契约的一种装运实现，契约允许任何修改上下文的实现。驱动的 `/compact` 流程：无钩子 → 报告 `no compaction plugin in this profile`；全部婉拒 → `nothing folded`；实现抛错 → 以 `(...)` 上报异常；被取消 → `(fold cancelled)`；拿到列表则就地替换会话消息、`turn_done(compact=True)` 落 `compact` 行、前端重放折叠后的记录、报告 `folded N -> M messages`；调用钩子时传 `trigger=manual, budget=None`。循环侧另有两处自动触发：每次模型调用前（回合首次调用及工具轮之间）以 `estimate_prompt_tokens` 估算 prompt token，模型声明 `context_window` 且估算越过 `context_window - reserve` 时以 `trigger=pressure, budget=context_window - reserve` 咨询 `session_context`，拿到折叠列表则替换账本并把折叠后的长度记为 `usage_anchor_from`（保留消息携带的 usage 仍作审计数据保留，但不再作为估算锚点）、经 `Sessions` 存储 `turn_done(..., compact=True)` 落盘并发一条 `NOTICE` 事件（TUI 与行模式都显示），随后用折叠后的消息发起调用；provider 返回 `context_overflow` 时以 `trigger=overflow` 咨询一次并重试该调用一次，若钩子婉拒、抛错或重试仍 overflow，则原样上抛最初的 provider 错误并结束回合（无重试循环）。provider 适配器把超过上下文限制的失败（HTTP 400/413 或结构化错误码/文本）归一为 `ProviderError.reason = context_overflow`。

命令规则在审查之前跑一步确定性判定。`agent-loop.allow` / `agent-loop.deny` 各是一组命令规则：一条规则点名一个头部（精确或 `:*` 前缀）加可选的 `path` 作用域（`.` 是项目子树，`~` 与 `$VAR` 展开，相对作用域从项目目录走）；复合命令按所在 shell 家族的分隔符表拆开——表与选择都在 `coco.api.shells`（平台决定：POSIX 说 bash，Windows 说 PowerShell；`COCO_SHELL` 可覆盖——家族名如 `zsh`/`pwsh` 或可执行文件路径，这是 POSIX 上的 pwsh 会话说明自己的方式，`shell_name()` 判族、`shell_executable()` 给出实际启动的二进制；家族名按折叠大小写的 basename 辨认并去掉尾随 `.exe`，未配置的 PowerShell 在 `powershell` 缺失时任何平台都回退 `pwsh`，Windows 可执行判定按 `PATHEXT`；PowerShell invocation 前置 `[Console]::OutputEncoding=[Text.Encoding]::UTF8;` 使输出为 UTF-8），工具的进程调用与规则层的拆分器读同一个名字，永不互相说谎；拆分器引号感知、转义感知，bash 的 `$()` 与反引号体整体跳过、注释从 token 边界开始且只丢当前行（后续行继续参与规则）——逐子命令沿 `cd` 跟踪目录（`cd /tmp && rm x` 的 `rm` 在 /tmp 下评估，裸 `cd` 回家，`cd -` 与解不开的目录不命中任何作用域），allow 需要每个子命令在自己的目录里命中，任一 deny 命中即拒：deny 优先，`allow` 策略下也拒；`python -m X` 与 `uv run python -m X` 以工具形匹配规则——规则看到 `X` 与 `uv run X`，deny 与 allow 双向同看原形与模块形，实际执行与钩子收到的仍是原文；带写文件重定向、输入重定向（`<`）或命令替换的子命令永不命中 allow——它们能写或运行规则看不见的东西（进程替换 `<(...)` 执行命令），无害的流搬移（`2>&1`、`>/dev/null` 及同类）在拆分前剥除——拆分器会在 `&` 处切开 `2>&1`——剥除只改匹配视图，不再取消命中；PowerShell 下拆分器按反引号转义、`''`/`""` 字面引号，`&`/`.` 是调用/点源操作符不作分隔符，`$null`/`2>$null` 与 `2>&1` 同样按无害流搬移剥除；规则在 PowerShell 下大小写不敏感（与 cmdlet/参数一致），每段除原形外还以 invoked 视图匹配（去掉前导 `&`/`.` 操作符与首 token 引号）；`find` 因 `-delete`/`-exec` 有意缺席内置集；内置只读集零配置生效（检查类头部、git 只读形态、`uv run pytest`/`ruff`、pyright/mypy/pylint/flake8 的裸形与 `uv run` 形；PowerShell 行点名 cmdlet 而非别名——别名表是动态的，`rm` 在 PS 里指 `Remove-Item`），`builtin_rules`（默认 true）把内置集加进 allow 侧、false 只留配置的规则，配置的 allow 追加在内置之后。工具的文件引导策略（cat/head/ls 改走文件工具）是 bash 分词器，其他 shell 上一律婉拒，规则与审查照常。规则判定之后、模型审查之前，`CommandRuleSpec` 钩子按交付顺序应答自己认识的命令——`allow` 即批准（一条 REVIEW 点名），`deny` 即拒签，`ask` 不是钩子的答案，钩子不能决就婉拒；钩子失败同审查一样 fail-open，报告一条 REVIEW 后照常走。这些规则与钩子是便利层，不是安全边界——引号、展开与拆分器看不见的东西照旧穿过，硬保证要靠人。

自动审查挂在工具调用的执行前，位于门槛之前。契约在 `coco.api.hooks.ToolReviewSpec`，覆盖每一个非只读调用——permissions 配置放行的、默认策略放行的，都在策略 deny 判定之后、门槛询问之前接受审查；只读工具整段跳过。实现的规格与 `session_context` 同构：async hookspec，pluggy 按交付顺序逐个 await，第一个非 None 的裁决生效，`None` 婉拒（轮到下一实现，全部婉拒则回落到正常审批路径）；实现抛错则由循环兜住，发一条 `REVIEW` 事件携带 `(auto-review unavailable: ...)`，同样回落正常审批路径；门槛的 `ask` 升级与操作者拒绝同样发 `REVIEW` 事件，拒绝理由不再只留在工具结果里——审查是安全网，fail-open 是契约的一部分，坏掉的审查器只报告、不挡路，也绝不在没把握时替人放行。`allow` 就是批准：调用直接执行，不再弹人工审批，执行前发一条 `REVIEW` 事件（`auto-review allowed <工具名>`，有理由时附理由）——放行本身不留别的痕迹，没有这一行，被审查的调用与未审查的调用在屏幕上无从分辨。`deny` 走循环既有的拒签路径：`(auto-review denied: <理由>)` 成为该调用的结果文本，TOOL_STARTED / TOOL_FINISHED 照发，模型读到理由并调整，回合继续。这三个自动审查包装与循环的其它拒签/错误包装一起列在 `coco.api.hooks.TOOL_REFUSAL_PREFIXES`，因此自动审查拒绝的回合按无进展计数、在 rail 上呈现为失败行，且不被当作文件改动。`ask` 升级：循环带着审查器的理由弹门槛重问操作者，无论该调用原本走哪条放行路径——审查前置，所以这就是它唯一的一次询问；操作者的否落在 `(denied by operator)`（操作者附了备注时为 `(denied by operator: <备注>)`），接不到 UI 的升级拒绝调用——无法送达人类的升级不能默默放行。装运实现是 `coco-auto-review` 发行版（插件 `auto-review`）：一次非流式模型调用当裁判，prompt 是一条 user 消息（固定审查指令 + 配置的 `auto-review.instructions` + 工具名与参数 JSON），固定审查指令把经 heredoc 或管道（`<<`、`<<<`、`| python`、`| bash`）喂内容给解释器或写文件命令的调用视为专用工具的活：medium 起评、倾向 deny、理由点名工具（文件内容给 write_file，代码落成文件再运行），回复按封闭协议解析——只认 `{"risk", "decision"[, "reason"]}` 的组合：allow 只配 low 且禁 reason，ask 只配 medium，deny 配 medium/high 且 reason 可选——越出组合即解析失败，与 provider 失败同归 fail-open 路径；裁决调用钉死 temperature 0。没有审查插件时钩子不存在，循环静默跳过。局限要说清：参数是模型生成的文本，直接进入裁判的 prompt，裁判可被其诱导，严格的解析只约束回复的形状，约束不了判断本身；裁判与发起调用的回合共用同一个模型与 spec，且只看见这一次调用，不见会话上下文；审查器补充权限与门槛，从不取代它们。审查也不免费：审查严格串行在阶段一里，一轮里 N 个非只读调用要付 N 次串行的模型往返，全部裁决落地之后才轮到任何调用执行。`auto-review.enabled`（默认 true）在插件 setup 时读取，与 `instructions` 同走声明的节：值不合声明类型是配置错误点名字段。禁用时 `review_tool` 立即婉拒（返回 `None`，零模型调用），改动在进程启动时生效，重载不重建插件。驱动装配后探测 `ReviewGuard` 能力并把状态交给前端；`auto-review` 发布 `core/StatusItem`（label `auto-review`）；TUI 状态带只消费 `status` surface 投影，按 `status.yaml` 布局顺序取同名标签，并把布局外的 `StatusItem`（如 `auto-review`）按 `order` 追加，无本地兜底值，行模式没有状态带。
命令拦截挂在 `run_command` 的 shell 启动之前。契约在 `coco.api.hooks.CommandSpec`：`command_policy(command, cwd) -> CommandVerdict | None`（`cwd` 是命令将运行于的已解析目录，实现可只声明 `command`），同步 hookspec，pluggy 交付各实现的裁决，工具取第一个非 `None`——后注册者覆盖内置策略。裁决三态：`serve` 不启动 shell，直接以 `tool` + `arguments` 调用文件工具，结果加 `[served by <tool>]` 前缀返回；`deny` 以理由作为该调用的错误文本（`(error: ...)`；一轮里只有这类拒绝时计入无进展计数）；`None` 照原样执行。内置实现随 `coco-tools` 发行（`CodingTools.command_policy`）：命令行先按 shell 分隔符切分（`&&`、`||`、`;`、`|`、`|&`、`&`、换行，引号内不算，流重定向如 `2>&1`、`2>&-` 先抹去，`&>`、`&>>`、`>|` 读作 `>`/`>>`；非写入命令后的重定向不遮住命令本身，`sed -i … 2>/dev/null` 照样拒绝），逐段裁决——任一段 deny 则整行以该段的理由拒绝；全是 serve 则整行 serve，`[served by …]` 首行列出各改道工具与各段（与结果里的 `(in <path>)` 一样统一使用 POSIX 分隔符）；管道里的过滤器由它前面的读段承载（`cat f | grep x` 是 pattern 读，`cat f | head -50`、`cat f | tail -5` 是行切片），承载不了的（`sort -u`、`wc -l`）从 serve 中略去并在首行写明；其余含无意见段（`git`、测试命令、`ls -la`）的行照原样执行，shell 反正要为那一段启动。读类（`cat` 含多文件、`head`、`tail`、`sed -n`、`nl`、整行打印或按行号选行的 `awk`、`ls`、单文件 `grep`）改道 `read_file`/`glob`，`tail`/`sed -n` 落成 `read_file` 的 `offset`（负值自末尾起算）/`limit`；纯 GET 的 `curl`（`http(s)://`，仅静默、跟随、头部一类旗标）改道 `web_fetch`；写类（`sed -i`、`perl -pi`、`tee`——管道之后的也算，来自普通写入命令（`echo`、`cat`、`:`、`true` 一类）的重定向，目标先解析（`Path.resolve(strict=False)`）再判定，只放行字符设备（如 `/dev/null`）与平台临时目录，`/proc/self/root`、`/proc/self/cwd`、`/dev/shm` 一类的目标照常拒绝，`cp`/`mv` 目标在 `cwd` 下已存在，`dd of=`、`sort -o`，解释器 `-c` 代码以写模式 `open`）拒绝并指名 `edit_file`/`write_file`；带数据、表单、上传、方法或输出旗标的 `curl` 与一切 `wget` 拒绝并指名 `web_fetch`；heredoc / here-string 输入（`cat << EOF > f`、`python3 << 'PY'`、`xargs <<< "$t"`、`<<$EOF`；算术左移与引号内的 `<<` 不算）先于一切拒绝并指名 `write_file`——内容先落文件再运行，经输入喂给解释器或写入命令正是专用工具要堵的口子；目录变更（`cd`、`pushd`、`popd`，`VAR=` 赋值、`builtin`/`command`/`exec`/`env` 前缀、子 shell 的 `(` 与分组的 `{` 之后的也算，`cd$IFS/x` 一样；`eval cd`、`bash -c 'cd …'` 是另一个 shell 的文本，留给循环的命令规则与闸门）拒绝并指名 `cwd`；读类操作数是绝对路径或 `~` 开头的不改道，交给 shell；命令替换、通配符仍不介入。`tools.intercept_commands: false` 关闭拦截。eval 沙箱孪生携带同一策略，parity 测试用同一命令表钉住两边裁决一致。`read_file` 的 `pattern`（文件内逐行正则）、`glob`（列目录）、`offset`/`limit`（分段读）是 `serve` 改道的落点，模型也可以直接使用。

`read_file` 的目录列举（`glob`）、`glob` 与 `grep` 共用同一个遍历：进入前剪枝搜索根以下的硬忽略目录（`.git`、`.hg`、`.svn`、`.venv`、`venv`、`node_modules`、`__pycache__`、`.mypy_cache`、`.pytest_cache`、`.tox`、`.nox`、`dist`、`build`），任意层级生效，`!` 取反与字面写出 `.venv/**/*.py` 都不能把它们带回。遍历只读搜索根及以下的 `.gitignore`，不读全局 gitignore、`.git/info/exclude` 或上层目录规则；规则由 `pathspec` 解析，支持注释、转义、锚定、目录尾斜杠与 `!` 取反，深层规则压过浅层，坏行跳过而其余规则照常生效。显式 `path` 指向文件时，`read_file` 与 `grep` 都直接读该文件、绕过忽略；指向目录时是新的搜索根，不继承上层规则，只应用该目录内及以下的规则与子目录硬忽略，显式目录自身即使名字在硬忽略名单里也照常进入。作为显式 `path` 的目录符号链接解析后只进入一次作为该根（自身规则生效、路径保留调用者写法、不读上层规则），根以下的目录符号链接不跟随，文件符号链接仍可检索；Windows 下硬忽略目录名大小写不敏感，目录 junction 视同目录符号链接不进入也不列出（作为显式根进入一次）。遍历用按路径段排序的惰性堆流式产出，只读到达下一个文件所需的目录，缺失或不可读目录不贡献条目且继续其余树；`read_file` 列举与 `glob` 共用 200 条上限，在忽略过滤后计算，输出顺序一致，到上限即停、不物化整棵树；`grep` 的 `include`/`exclude` 各是单个锚定（anchored）的 glob（按候选文件相对搜索根的路径整串匹配），`include` 先收窄、`exclude` 后排除，两者都在 2000 文件与 200 命中上限之前生效，`path` 指向单个文件时按该文件相对其父目录的 basename 匹配且过滤仍作用于显式文件，两者都省略时行为不变，空 pattern、绝对 glob 与尾部斜杠目录形式明确报错（目录下的文件用 `vendor/**` 这类递归形式）；Windows 输入路径与 glob 接受反斜杠，驱动器与 UNC 绝对 glob 按绝对形式拒绝。过滤后的文件取前 2000 个（`islice`），达到 200 条 hit 后不再读后续文件，当前文件继续扫到下一处匹配才标记截断，单文件扫描携带剩余 hit 预算且先检查大小再读。stat/read 抛 `OSError`（权限、消失、断链）或解码被拒的候选跳过并计数，其余文件照常计数；输出格式与截断提示不变，不新增跳过目录的提示。

文件工具共用一套严格解码：`read_file`、`write_file`、`edit_file` 与 `grep` 识别 UTF-8、UTF-32 LE、UTF-32 BE、UTF-16 LE、UTF-16 BE 的 BOM，隐藏 BOM 并按该编码严格解码；UTF-32 的 BOM 先于 UTF-16 检测，因为 UTF-32 LE BOM 以 UTF-16 LE BOM 开头，UTF-16 LE 文首为 NUL 码元的文件因此先命中 UTF-32 LE。BOM 只还原一份；非法 UTF-32 载荷抛 `UndecodableError` 并点名编码；无 BOM 的 UTF-32 不嗅探，其 NUL 字节仍按二进制拒绝。无 BOM 时先严格解 UTF-8；失败后含 NUL 或大量非文本控制字节判为二进制，其余以 Latin-1 单字节回退且必须逐字节往返。二进制或无法安全解码的文件：`read_file` 与 `edit_file` 明确拒绝并列出路径与编码或二进制原因，不输出替换字符；`grep` 跳过并在尾部统计。行尾按文件记录为 CRLF、LF、CR、无或混合，所有读写视图用 LF 视图（`read_file` 不暴露行尾 `\r`，LF 的 `old_string` 匹配 CRLF 文件）；已有单一风格跨编辑保持，无行尾文件在插入换行时与新文件都用平台默认行尾（Windows CRLF，POSIX LF）；混合行尾可读可搜，但写入前以 `MixedLineEndingError` 拒绝并说明先规范化，文件字节不变。写入先在内存用原编码编码完整新文本并拼回原 BOM，失败发生在任何写操作前；保留原 BOM 与文件权限。写入分两条路径：普通单链接文件与新文件经临时文件加 `os.replace` 原子替换，失败时旧文件不变，保留原 mode，owner/group 与 xattr 以 best-effort 复制，新文件 0600；多硬链接文件（`st_nlink > 1`）先把新内容暂存并 fsync，再按 inode 加进程内锁原地覆盖（从偏移 0 写并截断），保留 inode 与所有硬链接，写前失败旧内容不变，覆盖过程中失败可能留下部分内容，不保证崩溃原子性；原地路径在平台提供 `O_NOFOLLOW` 时不跟随符号链接打开，Windows 上该标志可能缺失、由覆盖前的 `fstat` inode 校验兜底。Windows 上 mode、chown 与 xattr 仅为 best-effort，0600 语义仅在 POSIX 成立。文本 `atomic_write` 统一编码 UTF-8，换行按平台：Windows 将孤立 LF 写成 CRLF、已有 CRLF 不二次转换、CR 保留，POSIX 原样 LF；`atomic_write_bytes` 按字节原样写出。符号链接写入落到其目标、链接保留；新建文件无 BOM 的 UTF-8。无法表示的新字符被拒绝且文件字节不变，绝不回退 UTF-8 或替换字符。摘要与字节数取真实原始字节（含 BOM），行数取 LF 视图；无 BOM 且 LF 的 UTF-8 与旧摘要一致，CRLF 文件按含 `\r` 的真实字节哈希（与旧版规范化摘要不同），同一版本内同一字节的读、重复读与写始终一致；repeat-read 缓存按原始字节摘要失效，只改字节而显示文本相同也会失效。摘要过期与解码失败是不同错误，过期拒绝不泄露当前摘要。错误类型 `BinaryFileError`、`UndecodableError`、`UnencodableError` 与 `MixedLineEndingError` 均为 `ValueError` 子类，信息点名路径、编码、二进制或行尾原因；无法编码时点名无法表示的字符并说明保留原编码。`after_write` 在失败时附带的 note 保留原错误的具体类型与消息、以原异常为 cause；类型无法重建时保留原对象并附上 note；带 errno 的 `OSError` 保留 errno，note 出现在模型可见的消息中。

系统提示词由 `system_context` 扩展点组装，契约在 `coco.api.hooks.SystemSpec`：每回合开始前，循环以 `root`（进程工作目录）、当前会话与当回合已解析的 `spec` 调用 `system_context(root, session, spec)`，pluggy 把各实现的片段一次性交付，循环用空行连接所有非 None 片段，放进当回合的 `ModelSpec.system`（frozen，贡献了内容就复制一份；无贡献则原样交还驱动）。`spec` 是整个回合共用的 frozen 实例，实现可以据此按模型特化片段——instruction 的纯 `model` 触发器由此从第一调用即在场。失败向上传播，与 `session_context` 同一条路径：失败与婉拒是两种结局。系统提示词不进入会话消息、不落盘：它是每次调用的状态，压缩摘要等一切历史机制都不感知它。提示词是组合式的：任何插件都可以贡献一个片段，例如 `coco-code-agent` 发行版的 `code-prompt` 就这样给默认 assembly 加上编码工作方式——profile 把 `context` 排在片段之后，pluggy 后注册先交付，因此基础提示词在前、人格片段续写在后。适配器按各自线格式安放：Anthropic 的顶层 `system`、Chat Completions 的首条 system 消息、Responses API 的 `instructions`；空串表示请求不带。装运实现是 `coco-context` 发行版（插件 `context`）：`variant` 选基础指令——默认是说明 coco 是编码 agent、工作目录与工作方式的完整片段，`minimal` 只写机制（身份、工作目录、工具调用与返回的形态、系统提示每回合重建且不进入会话）——再加可配置的 `instructions` 追加文本，部署级规则放这里；配置节 `context: {variant, instructions}`。`coco-clock` 发行版（插件 `clock`）不走 `system_context`，而是走 `TurnNotesSpec.turn_notes`：每次模型调用前读取本机本地时间，返回一行 ISO 8601 加英文星期，例如 `Current local time: 2026-11-11T14:23:05+08:00 (Wednesday).`，随该次调用作为一条 user 角色的调用时消息发出、不进账本；仅当读数与该会话上次交付的读数不同时才返回，同一读数的后续调用返回 `None`，因此系统提示词跨回合、跨工具轮次保持字节一致，缓存前缀不被失效。无配置，读取在钩子里而不在 `setup` 里，交付的时间总是对应所附的调用；按会话 id 在内存里记上次读数。`coco-skill` 发行版（插件 `skill`）走同一扩展点做渐进披露：片段只放技能目录——每个技能一行名字与描述（`- <name>: <description>`，按名排序，`max_chars` 预算截断），正文留在磁盘，模型命中描述时再调用 `skill` 工具取回。工具插件另经 `coco.api.tools.ToolGuidanceSpec.tool_guidance(session, spec, tools)` 贡献使用说明：循环以当回合的会话、已解析 spec 与 `tools_exclude` 过滤后的有效工具名集合调用各实现，把返回的行合成一个 `# tool guidance` 片段，追加在 `system_context` 片段之后，工具怎么用就写在拥有该工具的插件里，不必改基础提示词；没有任何一行存活时不加该标题。工具集合同经 `ToolsSpec.tools(session, spec)` 每轮聚合一次，插件可据会话或模型决定贡献哪些工具。profile 可在 `agent-loop` 节按名卸载工具：`tools_exclude`（默认空）在聚合之后过滤，被卸载的工具不进模型 schema，账本里遗留的调用按未知工具作答，未贡献的名字静默忽略；工具说明的实现据有效工具名集合省略被卸载工具的说明行，`tool_guidance: false` 则整体不注入 `# tool guidance` 片段。

指导文件由 `coco-instruction` 发行版（插件 `instruction`）经同一个 `system_context` 扩展点贡献。来源：配置主目录下的全局文件（默认 `AGENTS.md`）、从工作目录逐级向上找到的项目文件（默认 `AGENTS.md` 与 `CLAUDE.md`，外层先、近层后，同一路径只读一次）、全局 instruction 目录（默认 `<配置主目录>/instruction/`）与项目 instruction 目录（默认 `.agents/instruction/`）下的 `*.md`（文件名序）。片段以一段前言开头，每份文件一节、以 `# from <路径>` 开头，模型能分清一条规则来自哪份文件；一份都没找到时返回 `None`，不贡献片段。文件每回合重读，回合之间改动立即生效，读不了的跳过。配置节 `instruction: {project_files, project_dir, global_files, global_dir, include, ignore, max_chars, max_notes}`：名单置空、目录置空串即关闭该来源；`ignore` 按文件名（fnmatch）从全部来源减去，`include` 只白名单两个目录的扫描；字符预算 `max_chars` 从前往后花，越界的节截断并标注。`agent` 与 `code` profile 都列出 `instruction`，在清单里排在 `context` 与 `code-prompt` 之前——pluggy 后注册先交付，片段顺序因此是基础提示词、人格、指导文件。

目录里的 `*.md` 可带 frontmatter：`on:` 下的触发器 `tool`（精确工具名）、`path`（对调用的 `path` 参数 fnmatch）、`command` / `error` / `model`（正则，分别对调用的 `command` 参数、上一轮调用的结果文本、当前 `ModelSpec.id`），键间 AND、列表值 OR；可选的 `target` 标注指导归属的插件（只做标注），可选的 `once: true` 要求一次性注入。无 `on:` 的文件是静态指导，每回合在场；带 `on:` 的文件在触发匹配后武装，下一回合起进入片段并在会话内持续；`once: true` 的文件走一次性通道，契约在 `coco.api.hooks.TurnNotesSpec.turn_notes`：每次模型调用前，循环把上一轮执行的调用（`RoundCall`，调用与结果文本；首轮为空）交给各实现，非 None 的文本拼接为一条 human 消息随该次调用发出，排在已暂存的守卫 nudge 之前，不进账本、不落会话存储，`max_notes` 限制单次注入的条数。武装与已花状态在插件内存里按会话 id 记，进程重启重新武装。非法 frontmatter 的文件跳过，并报一次 `ERROR` 事件（`category: instruction`，点名文件与原因），回合不受阻。

技能由 `coco-skill` 发行版（插件 `skill`）提供，是同一份「按需指导」的另一形态：技能是 `<dir>/<name>/SKILL.md`，frontmatter 只读 `name`（缺省取目录名）与 `description`（必需），其余键忽略，Claude Code 的技能文件可直接放进来源目录；来源是 `project_dirs`（默认 `.agents/skills`，相对当回合的 `root`）与 `global_dirs`（默认 `skills`，相对配置主目录）的目录列表，后发现的同名技能覆盖先发现的。系统片段只列目录，正文由模型调用 `skill` 工具取回：工具只读，参数 `name` 与可选的 `arguments`，返回 `# skill: <name>`、技能绝对目录与正文，正文里的 `$ARGUMENTS` 被参数替换、相对路径按该目录解析；结果进账本，随后续会话保留。用户也能点名：`/skills` 列出目录，`/skills check` 逐技能列出质量 rubric 的缺失项（失败机制、可执行补救、高风险动作及其替代），`/skill <name> [arguments]` 在命令执行时读好正文，放进发起会话下一回合的系统片段——队列按会话 id 分开，`system_context` 只取当前会话的正文、渲染一次后清空，该回合的所有模型调用（含重试）都带着它，之后不再出现，会话切换不会把它交给别的会话；不进账本、不落会话存储，进程重启即失效。rubric 只建议，不拒绝文件、不改目录输出；正文短于 200 字符不判并标注为未判，不可读或解析失败的文件单独标注，结果随 `(path, mtime, size)` 的解析缓存只算一次。每次成功加载（工具或 `/skill`）发一条 `skill.loaded`，detail 带 `{name, path}`，工具加载另带 `session`；事件在回合内发出时继承该回合的 trace（`<session>:turn-N:<token>`），消费者用 `(trace_id, session)` 与 `TURN_FINISHED` / `GUARD` 关联。坏技能（frontmatter 不合法、缺 `description`、`name` 非法）跳过并报一次 `ERROR` 事件（`category: skill`）。`agent` 与 `code` profile 都列出 `skill`。

会话账本的第三条入口是 `coco.api.hooks.HistorySpec`：每回合首个模型调用之前，循环调用各实现的 `history_messages(session, spec)`，收集返回的消息并注册进账本。注册消息必须是 user 角色、文本内容、无工具字段，provenance 不得为 `HUMAN`——账本因此保持线格式完整，插件写入的文本也不会被记成操作者本人说的；用 `Message.context(text)` 构造。循环按相等去重（同一消息在一次会话里只注册一次，实现可以每回合重发全部内容），新消息追加在账本末尾，随后随回合一起落盘；末尾是会话存储游标的要求——`turn_done` 以「已落盘消息数」为边界落增量，中段插入会让游标重放旧消息、丢掉新注册的消息。注册成功发一条 `history.registered {count, chars}`。与 `TurnNotesSpec` 的分工：notes 只影响一次调用、不进账本；history 注册的是持久上下文。失败抛出、令回合失败；无实现时什么都不注册。

`coco-auto-learning` 发行版（插件 `auto-learning`）装运这条入口，学习对象是 coco 自己的会话：其他 agent 的转录（Claude Code / OpenCode）属于另一个特性，插件不读。它在 `.agents/coco/` 下维护 `memory.md`（`decisions` / `conventions` / `preferences` / `facts` 四节，纯 markdown，可直接编辑）、`records.jsonl`（操作者自己的消息，每条带稳定 id 与 seq，重复捕获不重复落盘，超过 `max_records` 保留最新，追加行显式 LF）与 `state.json`（摘要游标与上次摘要时间，经 `atomic_write` 原子落盘）；插件管理该目录下的 `.gitignore`，受管段由成对注释标记包裹 `*`，使目录内未追踪内容（含 `.gitignore` 自身）不出现在 git 未跟踪列表，而已追踪的 `memory.md` 不会被取消追踪；`.gitignore` 按字节读写，用户规则逐字节保留（含非 UTF-8），只删除完整配对的受管块并在末尾保留一个受管块，孤立或未闭合的标记保留，CRLF/LF/CR 各自重复加载幂等且新块沿用文件行尾；文件不可读时保持原样、不覆盖；不写项目根 `.gitignore`，不执行 git 命令；旧版无标记规则（`records.jsonl` / `state.json` / `*.tmp`）在下一次 `load()` 时迁移为受管块，混有用户规则时保留旧规则并追加受管块。捕获是确定的、即时的：每回合把 human 来源的消息去重后追加进 `records.jsonl`，插件自己注册的 agent 来源消息不会被再次捕获；`/learn <text>` 立即把一条决策写入日志与 `memory.md`。初始化只发生一次：会话启动时由后台任务把未摘要记录蒸馏进记忆，`/learn` 可手动再来一次；运行中的会话不再扫描，之后只使用生成好的 `memory.md`。蒸馏要求配置 `summarize.model`（`type` 指定适配器，`url` / `secret_name` 可改端点，`effort` 原样作为 `reasoning_effort`），输出按固定四节 schema 解析，合并时按大小写与标点归一化去重、按节与整文件设上限；调用非流式，不扰动前端正在显示的回合，`min_interval_seconds` 在会话之间节流。账本中尚无记忆帧时，插件把 `memory.md` 以一条 agent 来源消息注册进历史；`/learn` 立即初始化；`/memory` 显示当前记忆。空回复不再被当作 `NONE`：摘要游标保持不动，记录留待下次重试。后台失败统一记为 `auto-learning.failed` 事件，永不影响回合。`COCO_AUTO_LEARNING=0` 令插件完全惰性。`agent` 与 `code` profile 都列出 `auto-learning`。

每回合后（和启动时）驱动做一次超限提醒：估算口径与循环的自动折叠触发共用 `coco.api.models.estimate_prompt_tokens`——取最近一条位于 `session.usage_anchor_from` 及之后、带 provider usage 的消息所报告的完整 prompt token（含缓存、系统提示与工具），其后的消息按内容标定估算（字符数/4、每图固定名义 token 与每条消息开销），无可用锚点时全量按内容估算；折叠会把边界移到折叠后的长度，边界随每条落盘行写入 `usage_anchor_from` 并在加载时恢复（旧转录无此字段时回退为最后一条 `compact` 行的消息数）——对当前选择的 `meta.context_window`，越过 70% 报告一次 `context ~N% of window — consider /compact`；每次越过只报一次，回落到线下重新武装（一次 `/compact` 折叠到线下即重新武装）；未配置 `context_window` 时全程静默。提醒只是告知；是否自动折叠由装配的 `session_context` 策略决定（`coco-compaction` 的 `auto` 默认关闭）。

模型调用的传输策略统一在契约层：`coco.api.provider.complete_with_policy` 只对 `429` 做指数退避（`base_seconds` 逐次翻倍、封顶 60 秒，等待次数由调用方给），其余 provider 错误立即上抛；调用方各自决定 `retries` 与 `base_seconds`，并经 `on_attempt` 记账、`on_wait` 报告等待。循环把自己每次尝试计入回合守卫的 `model_calls`；审查裁判、压缩摘要与 `monitor` 门面的内层调用同样走这条策略，但不经过循环的计数回调，因此不计入回合预算——门面内部花掉的是审查与监督的成本，不是回合的成本。循环另有 `agent-loop.call_timeout_seconds`（默认 0，关闭）：一次模型调用从发出到收完的总墙钟，流式输出不会触发 provider SDK 的请求/读超时，这道墙才会把一直吐 chunk 的调用切断，并以 `timeout` 类别结束回合；`call_timeout_retries`（默认 0）让被切断的调用重新开始，每次仍受同一道墙约束，每次重试发一条 `RETRY` 事件。

## Context 与所有权

核心最不可替代的部分。每个注册都记在所属插件名下，撤销因此能精确到插件：

| 注册 | 记在哪 |
|:---|:---|
| `provide(cap, name, obj)` | `_caps` + `_caps_of[key]` |
| `register_hookspecs(spec)` | `_pm`（pluggy） |
| `register_hooks(obj)` | `_pm`（pluggy）+ `_hooks[key]` |
| `subscribe(handler, …)` | `_subs[key]`（订阅句柄，dispose 时取消） |
| `task(coro)` | `_tasks[key]`（每个任务一个取消作用域） |
| `on_shutdown(cb)` | `_shutdown[key]` |
| `register_resource_controller(kind, controller)` / 资源定义 / watch 订阅 / 调谐任务 | `ResourceRuntime` 按 owner 账本；`dispose_owner` 时撤销控制器与定义、取消 watch 与 worker、清除内存实例 |

`installing(key)` 之后的所有注册都归 `key`。注册只在 setup 期间允许，且实现名必须先在 `provides` 里声明——这是 `select` 能在 setup 之前校验的前提。

`register_hookspecs` 是唯一不随 dispose 撤销的注册：pluggy 没有移除 spec 的接口，而且 spec 是契约，其他插件可能仍要实现它。它的生命周期是进程。同一个 spec 类被多个贡献者声明只算一次（幂等）：一个契约可以有多个装运实现，谁先 setup 谁声明，装配顺序不构成约束；不同的类复用同一 hook 名仍被 pluggy 当场拒绝——那是相竞的契约，不是同一契约的重复。

`dispose(key)` 的固定顺序：取消作用域 → 取消订阅 → 注销钩子 → 执行关闭回调（LIFO，带超时）→ 抹掉它提供的能力名。**钩子注销与关闭回调各自独立 try/except，单个失败不中断后续，错误汇总后一次报出；作用域与订阅的取消只是置标记，不会失败。**

`task()` 需要 task group，而 core 不拥有 task group——它是驱动者的东西。没给就报错，不在 core 里养一个。

## 核心不含什么

- 任何具体协议：`Loop` / `Toolset` / `ResourceFront` 与应用内部的 `DriverChannel` / `ApprovalSeat` 属于应用层（`coco.agent.capabilities`），`Tool` 与 `Sessions` 契约在 `coco.api`；资源运行时只承载定义、存储、watch、调谐、动作与迁移机制，不认识业务 kind；
- 任何具体扩展点：`tools(session, spec)` 之类的 hookspec 由定义它的层注册；呈现清单与 UI 渲染住在各 UI 发行版，资源 YAML 只声明字段与动作；
- 模型调用、工具实现、Agent Loop、会话存储格式、权限规则、沙箱、UI 渲染；
- 任何 `openai` / `docker` / `react` 这类业务名词；
- 任何插件实现：内置的也没有，`default` Profile 就是空列表；
- 生命周期编排（setup 顺序、回滚、关闭）——它在 `coco.runtime`，不在 core。

## 验收

| 检验 | 结果 |
|:---|:---|
| 空 Profile 能启动 | `coco doctor` → `default: ok (0 plugin(s))`，退出码 0 |
| 依赖缺失报错清晰 | 见「求解」表，附缺失名与可用名 |
| 环依赖被检测 | 拓扑排序后残留即报，不进死循环 |
| 卸载后副作用完全撤销 | 能力、钩子、取消作用域、关闭回调逐项核对无残留 |
| 求解能不执行 setup | `coco explain` 与 `coco doctor` 走 `plan_for`，无副作用 |
| 装配失败不留半成品 | 任一 setup 抛错即逆序回滚，错误汇总报出，有测试 |
| 关闭能撤销全部副作用 | 取消作用域、钩子、能力名、关闭回调逐项核对 |
| 事件总线内循环不递归 | 栈深恒定，广度优先，有测试 |
| 环路不挂住 | 两道界各挡一种形状，有测试 |
| 层间 import 单向 | `.importlinter` 拦 api→core、core→runtime/cli、runtime→cli；各插件发行版只依赖 `coco-api`，且彼此互不 import（`plugins-are-independent`，做过负向验证） |
| 资源定义规划期校验 | 坏 YAML、未知字段（含呈现键）、重复全称类型、非法 scope/retention 组合、非法动作与坏迁移目录在规划期失败（`tests/test_resources_definitions.py`） |
| 资源运行时契约 | 非法意图被拒且资源不变，spec 写入推进 generation 并入队，status 写入只广播，陈旧 status 冲突并重调谐，调谐合并与退避，dispose 清理所有权，SQLite 单事务版本递增与冲突，迁移 up/down 顺序、回滚、隔离与双向审计（`tests/test_resources_*.py`） |
| UI 作为消费方 | `coco-api` 不导出视图、节点或能力类型；TUI 持有呈现清单并从普通字段本地投影；收件箱、Inspector 与状态条由清单跨 runtime 聚合；UI 本地状态不落资源（`tests/test_ui_contract.py`、`tests/test_panels.py`、`tests/test_tui.py`） |

## 装配、运行时与前端端口

`coco.api.assembly` 把装配请求从进程全局拆出来：`ProjectRef` 标明项目工作目录，`PluginSource` 描述插件类与可选工厂，`AssemblyRequest` 携带 profile、项目、显式配置、外部插件来源、额外插件、外部 profile 文件和运行 id。`coco.core.plan.plan(request)` 是新的规划入口，`plan_for` 保留为兼容包装；`PluginSource.build()` 在 setup 阶段构造实例，`Assembler` 仍统一负责所有权、回滚与关闭。`coco.core.config.load(root)` 与 `project_config_file(root)` 支持显式项目根；`Context` 暴露 `root` 与 `project`，工具和上下文钩子据此工作。

`coco.api.front` 描述前端与运行时的公共边界：`RuntimeRef`、`FrontEvent`、`ApprovalRequest`、`FrontSnapshot`（含 `definitions`）、`RuntimeHost` 与 `RuntimePort`，以及协议帧 `DefinitionFrame`、`ResourceSnapshotFrame`、`ResourceEventFrame`、`IntentFrame`、`IntentReplyFrame`；`FrontPort` 是运行时侧的前端回调。`RuntimePort` 暴露 `resources`、`resource_definitions()`、`list_resources()`、`watch_resources()` 与 `apply_resource_intent()`；交互前端只提供 `ResourceFront`，旧 `Console` / `Gate` / `PanelFront` 协议已退场，驱动与行模式改用 `coco-agent` 内部的 `DriverChannel` / `ApprovalSeat`。`coco.agent.runtime.LocalRuntimeHost` 在同一进程按装配创建运行时，`ProcessRuntimeHost` 通过 `python -m coco.agent.runtime.daemon` 的换行分隔 JSON stdio 帧连接进程外运行时（编解码字段级定义、普通资源快照/事件、意图与领域结果），两者向 `RuntimeFrontHost` 提供同一组 `RuntimeView` 语义调用。

`coco.api.tasks` 定义 `TaskInfo`、`BackgroundTasks` 与任务事件约定；`coco-tools` 按装配提供任务服务并在后台任务启动、状态变化和退出时发出事件、提供停止能力。`coco-sessions` 在会话记录中保存可选的 `project`/`cwd`，旧记录保持缺省空值，由前端归入未归类。
