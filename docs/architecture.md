Title: coco 最小核心
Author(s): gemo
Last updated: 2026-10-30
Status: 已实现

本文描述**当前代码**。

配置分层、入口点发现、Profile 解析、能力求解、Context 所有权、事件总线全部就位；runtime 的装配序列与生命周期也在。
核心不含任何内容：没有 Agent Loop，没有 provider，没有工具，没有 UI。`coco run` 装配后托管事件循环；`coco ls / explain / doctor` 只做发现与求解，不执行任何 `setup`（发现阶段会 import 插件模块）。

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

    cli --> config[分层配置<br/><i>core/config.py</i><br/>浅合并 → frozen 快照]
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
| `coco.api` | 契约面：数据模型、`Plugin`、`Context` 协议、追踪上下文、provider 门面（`Model`）、工具契约（`Tool`）、命令扩展点（`Command`）、hookspec 标记、错误类型 | 无 coco 层 |
| `coco.core` | 机制：配置、发现、Profile 注册表、求解、Context、事件总线、静态规划 | `coco.api` |
| `coco.runtime` | 生命周期：装配序列、回滚、关闭、事件循环宿主 | `coco.core`、`coco.api` |
| `coco.cli` | 界面：`ls` / `explain` / `doctor` / `run` / `secret set·list`，外加经 `coco.commands` 入口点发现的应用命令 | 全部 |
| `coco.agent` | 应用层：agent 循环（工具回合）、ChatUI（TUI / 行模式）、chat 入口 | 全部 |

方向单向，`.importlinter` 强制（做过负向验证）：

- `coco.api` 不 import `coco.core` / `coco.runtime` / `coco.cli` / `coco.agent`；
- `coco.core` 不 import `coco.runtime` / `coco.cli` / `coco.agent`；
- `coco.runtime` 不 import `coco.cli` / `coco.agent`。

`coco.api` 是独立发行版 `coco-api`，`coco` 依赖它、反向不成立。全部发行版共用顶层目录 `coco/`，按 PEP 420 隐式命名空间包组织——谁都不提供 `coco/__init__.py`，各自贡献自己的子树。

## 包布局

```
packages/
  coco-api/                 # 发行版 coco-api
    src/coco/api/
      models.py             # Message / ToolCall / Session / Event / Provenance
      plugin.py             # Plugin 基类（provides / requires / wants）
      context.py            # Context 协议
      config.py             # 配置模型（msgspec，frozen）
      tracing.py            # Trace 与 push / pop（因果链 + 流，ContextVar）
      hooks.py              # 扩展点标记（hookspec / hookimpl），不含任何 hook
      errors.py             # 错误类型（含 BusOverflow / BusClosed）
      provider.py           # Model 协议、命名配置池、预设目录声明
      tools.py              # Tool 协议与工具扩展点（hookspec + ToolPlugin）
      __init__.py           # re-export 契约面
  coco/                     # 发行版 coco
    src/coco/
      cli.py                # ls / explain / doctor / run / secret + 入口点发现的应用命令
      core/
        config.py           # 分层配置与合并
        constants.py        # 可调常量（容量、预算、宽限）集中地
        discovery.py        # 入口点发现
        registry.py         # Profile 注册表
        resolve.py          # 能力求解、拓扑排序、选择校验
        context.py          # 能力表、钩子注册、所有权账本
        bus/                # 事件总线，按职责拆开
          bus.py            # EventBus 门面：只决定何时在四个协作对象间移动
          queue.py          # 唯一的优先级出队实现，入口与邮箱共用
          intake.py         # 入口队列、seq 与 trace 戳记、生产锁
          router.py         # 订阅表、(trace, 订阅) actor 与按事件类型的路由索引
          mailbox.py        # 订阅句柄（含唯一 id 与流名）
          liveness.py       # 忙/闲信号、处理器计数、轮预算、毒化标记
          host.py           # actor 所在 task group，跨线程唤醒
          __init__.py       # re-export EventBus
        plan.py             # 发现 + 求解，无副作用
        toml.py             # 一处 TOML 读写
        paths.py            # 一处目录解析（XDG / 平台目录）
      runtime/              # 生命周期，核心之外（驱动注入接缝：extra 由调用方带 key）
        app.py              # 启动与关闭序列（drive 是驱动者的协作点）
        assembly.py         # setup / 回滚 / 关闭
      profiles/
        default.toml        # plugins = []，空装配
  coco-agent/               # 发行版 coco-agent：应用层，全部以扩展接入
    src/coco/agent/
      capabilities.py       # Loop / Gate / Console——应用自己的能力
      loop.py               # agent-loop：工具回合循环（审批串行、执行并行、账本按调用序）
      bridge.py             # trio 宿主与 TUI 线程的交接
      tui.py                # ChatUI：Rail 布局的 TUI（见 docs/tui-design.md）+ 行模式
      cli.py                # coco chat 入口（coco.commands 应用命令）
      commands.py           # agent-commands：内置命令插件
      provider.py           # agent-echo：EchoModel 参考实现（Model 来自 coco.api）
      profiles/agent.toml   # plugins = [tools, agent-loop, agent-echo]
  coco-provider-openai/     # 发行版：Chat Completions 与 Responses 双适配器（convert.py / convert_responses.py，官方 SDK）
  coco-provider-anthropic/  # 发行版：Messages API（convert.py，官方 SDK）
    # 两者只依赖 coco-api：实现 coco.api.provider.Model，自带各自 profile。
    # 实例是配置不是代码：各自配置节里的命名配置池（[openai.models.fast] 等，
    # 池里没有默认），complete(model=名字) 即调用时切换，名字由调用方（chat
    # 驱动）选定，条目可自带 base_url 与 api_key_secret。密钥经 coco secret
    # set 或 chat 的模型菜单写入 credentials.toml，自动加密为 enc:v1 值，
    # ctx.secret 透明解密。
  coco-tools/               # 发行版：内置编码工具集（read_file / write_file / edit_file / run_command / glob / grep）
```

真实的模型 provider 是各自的发行版：导入层只依赖 `coco-api`，实现 `coco.api.provider.Model` 并以自己的名字注册为插件；包间的相互适配发生在契约层。命名配置池没有默认，选哪个配置由调用方（chat 驱动）在会话里决定；provider 拒绝没有选择的调用。自带的示例 profile 以数据列出应用插件（`agent-loop`、`tools`），因此 provider 发行版在打包层声明对 `coco-agent` 与 `coco-tools` 的依赖。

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

事件种类是封闭集：`TURN_STARTED` / `TOOL_STARTED` / `TOOL_FINISHED` / `TURN_FINISHED`，由 agent 循环发出；`detail` 载荷约定见 `EventKind` docstring。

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

## 配置分层

优先级从低到高，各来源按节合并：同名键两层的值都是映射时合并一层（低层未冲突的键保留），其余冲突取高层值。

| 层 | 位置 |
|:---|:---|
| 全局 | `<config>/config.toml` |
| 项目 | `.coco/config.toml`（相对工作树，随仓库走） |

`<config>` 由 `core/paths.py` 解析：Unix 走 XDG 规范（尊重 `XDG_CONFIG_HOME`），macOS 与 Windows 走各自的平台目录。用户侧目录可由 `COCO_CONFIG_HOME` 覆盖，测试与容器据此搬迁而不碰 `$HOME`；项目配置不受影响，它始终相对工作树。

每个节对应一个 `msgspec.Struct`，合并后一次性 `msgspec.convert`：错误带字段路径，一次报完。结构一律 `frozen=True`，配置因此天然是只读快照。

**已知节里的未知键报错，未知的顶层节放行。** 前者是拼写错误（`[select] chat = 1` 当场失败），后者是插件自己的命名空间，原样收进 `plugin_config`——核心不认识插件的字段。插件通过 `ctx.config()` 只读到自己那一节（按插件 key 命名空间），`ctx.plugin` 就是它在 profile 里的名字。

## Profile

Profile 是数据：一列插件名。它**从不 import 插件类**，所以分不出内置与第三方，两者也就没有差别。哪个实现被选用不是 Profile 的决定——`[select]` 映射在配置层。列表顺序也是 Profile 的决定：依赖合法时，插件按列表顺序 setup（`coco explain` 显示的 order 就是它）。

两个来源，用户优先：`<config>/profiles/<name>.toml`，然后是随包分发的 `coco.profiles` 数据包（可为空——纯核心构建可以一个 Profile 都不带）。同名时用户覆盖内置。

## 求解

`resolve.solve(names, discovered, config, profile)` 产出 `Plan(order, selected, profile)`。纯静态，不执行任何 `setup`。

任一失败即启动失败，并列出缺失名与可用名：

| 失败 | 例 |
|:---|:---|
| Profile 里的名字未被发现 | `profile names plugin 'x', which was not discovered` |
| 硬 `requires` 无提供者 | `plugin 'l' requires SomeProtocol, which nothing provides` |
| `[select]` 指名的实现不存在或指空 | `[select] SomeProtocol = 'nope' has no provider` |
| `[select]` 指名的能力没有任何提供者 | `[select] NoSuchProtocol = 'x' names no capability` |
| 同一实现名被两个插件提供 | `implementation 'l' is claimed by both …` |
| `requires` 成环 | `dependency cycle among: …` |

空插件列表不属于任何一类——`Plan(order=())` **是成功的结果**。校验器是用来拦写错的，不是用来拦空集的。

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

`installing(key)` 之后的所有注册都归 `key`。注册只在 setup 期间允许，且实现名必须先在 `provides` 里声明——这是 `[select]` 能在 setup 之前校验的前提。

`register_hookspecs` 是唯一不随 dispose 撤销的注册：pluggy 没有移除 spec 的接口，而且 spec 是契约，其他插件可能仍要实现它。它的生命周期是进程。

`dispose(key)` 的固定顺序：取消作用域 → 取消订阅 → 注销钩子 → 执行关闭回调（LIFO，带超时）→ 抹掉它提供的能力名。**钩子注销与关闭回调各自独立 try/except，单个失败不中断后续，错误汇总后一次报出；作用域与订阅的取消只是置标记，不会失败。**

`task()` 需要 task group，而 core 不拥有 task group——它是驱动者的东西。没给就报错，不在 core 里养一个。

## 核心不含什么

- 任何具体协议：`Loop` / `Gate` / `Console` 属于应用层（`coco.agent.capabilities`），`Tool` 契约在 `coco.api`；
- 任何具体扩展点：`tools()` 之类的 hookspec 由定义它的层注册；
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
| 层间 import 单向 | `.importlinter` 拦 api→core、core→runtime/cli、runtime→cli，provider 包与 `coco-tools` 只依赖 `coco-api` |
