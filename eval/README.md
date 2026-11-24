# eval/ — 本地 agent 评测轨

测的是 coco 框架。同一批题目、同一批模型，跑两个 leg：

- **coco leg**：`coco chat` print 模式驱动完整框架（agent loop、工具、会话持久化）。
- **anchor leg**：裸 OpenAI-compatible API 直连同一模型，控制对照。anchor 永不计入 coco 成绩，只用于归因（提升来自框架还是模型）。

两个 benchmark leg：
- **text = GAIA** validation 纯文本子集（30 题，seed 20261113 预注册）
- **code = terminal-bench-core 0.1.1** 子集（24 题，seed 20261113 预注册，从 63 题候选池抽样）

## 预注册声明

唯一绝对标准是**每任务通过率**（per-task pass rate）。子集在完整跑分前冻结；冻结信息全部在 [legs.yaml](legs.yaml)：

- `seed: 20261113`
- GAIA：validation split，排除官方哑行 `0-0-0-0-0`，text-only（`file_name` 为空）且 `Final answer` 非空，task_id 升序后 `random.Random(seed).sample(pool, 30)`（CPython 3.14）。id 清单已于 2026-11-14 首次下载时冻结进 legs.yaml（`--print-ids` 可复算核对），legs.yaml 是唯一权威。
- terminal-bench：任务来源 = 上游 registry 的 terminal-bench-core 0.1.1 子集（80 id），过机械过滤（单容器、FROM 含 ubuntu/debian/python/alpine、instruction 无 live-web 信号正则命中），得 63 题池；`random.Random(20261113).sample(sorted(pool), 24)` 冻结出 24 题。池、规则、24 题清单都在 legs.yaml。
- 每任务 agent 阶段超时 1800s，并发 2。

## 校验复跑预注册（2026-11-18）

incomplete-turn 守卫（`c73033b`）的验证轮使用 13 题配对子集，不改变上方冻结抽样：

- 子集：`legs.yaml` 的 `validation_rerun.ids`（来源轮 mid leg 有有效 transcript 的题），两 coco legs。基线 `gaia-20261116t`。
- 唯一绝对标准仍是每任务通过率；跨轮只陈述题级翻转（n=13，二项标准误约 1.9，合计分差在噪声带内不作结论）。
- 本轮配置保持默认；`context.instructions`（answer-only）与 `agent-loop.max_rounds=60` 是后续独立轮次，明确排除在本轮之外。
- prediction 为 `(empty reply)` 或 `(unparsed tool call)` 的 cell 记为「守卫命中未恢复」，单列统计，不计基础设施失败。

## 轮次记录

| run | 日期 | 被测框架状态 | 配置差异 | 有效性 |
|---|---|---|---|---|
| gaia-20261115v | 2026-11-15 | 克隆事务、trace、reasoning 侧车前的基线 | 默认 | 有效（配对基线） |
| gaia-20261115s | 2026-11-15 | 状态契约初版、量化中止 | 默认 | 无效：真实 429/402 污染 |
| gaia-20261116t | 2026-11-16 | 状态契约终版、抖动重试、进程组终止、reasoning 侧车 | 默认 | 有效（配对基线） |
| gaia-20261118a | 2026-11-18 | `c73033b`（incomplete-turn 守卫、后台清理） | 默认 | 有效：17/26，mid 7/13、long 10/13 |
| tb-20261118a | 2026-11-18 | `34e4cfc`（题面补丁） | 默认 | 无效：共享 config home 缺 `select: Gate: sandbox`，工具全被拒 |
| tb-20261118b | 2026-11-18 | `34e4cfc`（题面补丁） | 默认 | 有效：4 题 × 2 legs，fix-git 2/2，无构建失败 |
| gaia-20261118a-anchor | 2026-11-18 | `c73033b` | 默认，anchor 两个 leg | 有效：mid 3/13、long 4/13 |
| gaia-20261118b | 2026-11-18 | `c73033b` | answer-only system 指令 | 有效：coco mid 8/13、long 8/13；anchor mid 4/13、long 4/13（含 1 个 429） |
| gaia-20261118c | 2026-11-18 | `c73033b` | `agent-loop.max_rounds: 60` | 有效：mid 8/13、long 8/13；无分数收益 |
| gaia-20261120a | 2026-11-20 | `58805bc`（work-guard、后台任务） | 默认，全量 30 | 有效：mid 18/30、long 12/30（provider 错误重试后无污染） |
| tb-20261121a | 2026-11-21 | `58805bc`（work-guard、后台任务） | 默认，全量 24 | 有效：mid 16/24、long 8/24（provider 错误重试后无污染） |
| cc-20261121a | 2026-11-21 | Claude Code 原生 CLI（driver `ced29d2`） | 别名 `mid-model[1m]`，24 题全量 | 有效：15/24；2 题触及 1800 s 上限，无 provider 错误 |
| cc-20261122a | 2026-11-23 | Claude Code 原生 CLI（driver `8347648`） | 复跑 `cc-20261121a` 的 9 个失败题，配置不变 | 有效：4/9 翻回通过；5 题两轮同向失败 |
| gaia-20261121b | 2026-11-21 | `58805bc` | `work-guard.enabled: false`，13 题子集 | 有效：mid 7/13、long 5/13（守卫因果对照） |
| gaia-20261124a | 2026-11-24 | `58805bc` | driver `--new` 修复后的干净重跑，全量 30 × 2 legs | 有效：60/60 单 turn；mid 3/30、long 11/30。mid 与 18/30 不可比：同窗口内模型输出由简洁变为冗长（旧首跑 1/30 多行，本轮 19/30） |
| gaia-20261124b-off | 2026-11-24 | `58805bc` + 守卫修复 `ff00096`（节点工作树同步） | 13 题子集，strict 关 | 有效：7/13 |
| gaia-20261124c-strict | 2026-11-24 | 同上 + strict `88c57f4` | 13 题子集，`agent-loop.strict_final_answer: true` | 有效：9/13（+2：`04a04a9b` 归因 strict，`e4e91f1c` 为同窗口噪声）；无回归 |
| gaia-20261124d | 2026-11-24 | 同上 + capilogue strict `0ca79ca` | 复跑 `935e2cff` 验证 capilogue 缺口 | 有效：PASS（`Research`，未触发 capilogue；机制由单测钉死） |

## 后续实验轮（预注册）

两项实验各自独立成轮，互不同轮，也不与 `gaia-20261118a` 混合；每轮报告只与同子集的默认配置轮做题级翻转对照。

### answer-only system 指令

- 目的：把「只输出最终答案」从 user prompt 提升为 system 指令，检验单位后缀、叙述性结尾这类格式错答是否减少。
- 指令文本（精确）：`Output only the final answer.`
- 注入方式：coco legs 用独立的 `/workspace/eval/config-home-answer-only`（config.yaml 的 `context.instructions`）；anchor legs 在同一次请求的 messages 前加同文本 system 消息（driver 的 `--system` 参数）。
- 范围：`validation_rerun.ids`，两 coco legs 与两 anchor legs；其余配置默认。
- 判读：题级翻转对照 `gaia-20261118a`；该轮绝对分不与默认轮混合陈述。

### max_rounds=60

- 目的：检验 40 轮上限是否为触顶题的瓶颈。
- 配置：独立 `/workspace/eval/config-home-maxrounds`（config.yaml 的 `agent-loop.max_rounds: 60`），其余默认。
- 范围：`validation_rerun.ids`，两 coco legs。
- 判读：对照 `gaia-20261118a`；记录 `round_limit` correction 次数与触顶题的题级结果。

### strict final answer（2026-11-24）

- 目的：当前模型窗口的 GAIA 失败以终局答案形态为主（干净重跑 27 个 mid 失败里 19 个是答案在但多行/markdown）。prompt 里已有 “Output only the final answer.” 但模型不听，所以改在 loop 的终局回复上做形状校验。
- 机制：`agent-loop.strict_final_answer: true` 时，多行、>200 字符、markdown 强调/代码、列表或标题开头的终局回复触发一次纠正调用，要求单行裸答案；纠正回复不可用时保留原回复。capilogue（轮数耗尽/守卫停止后的收尾）同样用严格提示，并对仍然冗长的回复再纠正一次。
- 配置：`/workspace/eval/config-home-gaia-strict`（共享配置 + `agent-loop: {strict_final_answer: true}`）；默认 profile 不开启。
- 范围：13 题子集、mid leg；两臂同窗口顺序执行，唯一差异是开关。
- 结果：off 7/13 → strict 9/13；3 次触发，1 次可归因救回（`04a04a9b` 多行 → `41`），1 次纠正后值仍错（`48eb8242` → `80`，非格式问题），1 次暴露 capilogue 缺口（`935e2cff`，已修）。无回归。
- 限制：单行带单位的答案（`5d0080cb` 的 `0.1777 m³`）不触发形状校验，仍判错；n=13 的 +2 在噪声带内，需全量轮确认。

## 计分规则

- **GAIA**：extractor-only。只取最后一轮的回复正文（`coco chat` stdout），过 GAIA 官方 scorer 的归一化比对（本仓 eval/scorer/gaia_score.py 是官方实现的忠实移植，含 canonical 自测）。模型必须自己输出最终答案；任何解释性文字都会导致不通过——这是官方口径，不是本轨的附加规则。
- **terminal-bench**：每任务容器内跑任务自带的 `bash /app/run-tests.sh`（`TEST_DIR=/tests`），退出码 0 即通过。测试超时用任务声明的 `max_test_timeout_sec`；超时仍判失败，`result.json` 的 `test_phase_timed_out` 为 true 以便分类。
- 提取器是唯一判分口径：GAIA 与 anchor、tb 全部同口径。

## terminal-bench 本地补丁

`eval/tasks-patches/` 修复四个上游任务定义；`run_tb.py` 构建前把选中任务复制到本轮结果目录并叠加替换文件，构建与测试拷贝都使用该副本。`manifest.yaml` 记录上游 commit、原文件 sha256、替换文件与原因。补丁内容：

- `fix-git`：`setup.sh` 克隆的上游源仓已 404，改为本地 fixture 重建基线历史，并把 “Move to Stanford” 变更留在 master 之外的悬挂提交里。
- `intrusion-detection`：Dockerfile 用 `COPY <<EOT` heredoc 写夹具，经典 builder 报 “COPY failed: no source files”；改为从叠加目录常规 `COPY`。
- `build-tcc-qemu`：`tests/test_outputs.py` 在模块导入时调用 `test_expect()`，pytest collection 阶段即运行 qemu 并以 IndexError 失败；删除导入期调用并给 `split("echo $?")` 加边界保护。
- `raman-fitting.easy`：`task.yaml` 要求 `amplitude` 键，测试读 `G_peak["A"]`；指令与模板统一为 `A`。

打过补丁的 cell 与上游榜单不可直接横向比较，报告单独标注。

## Claude Code leg（tb）

`eval/run_tb_claude.py` 用 Claude Code 原生 CLI 在同一批 tb 任务与同一批本地补丁上跑分，衡量该 CLI 自身工具面在同一 mid 模型上的成绩。结果与 coco leg 并列展示，不并入 coco 成绩。

- 二进制：评测节点的 `/root/claude` 以只读 bind mount 挂到任务容器 `/usr/local/bin/claude`（`-v /root/claude:/usr/local/bin/claude:ro`），每任务挂载一次，不复制、不进镜像。
- 网关：agw provider 的 url 去掉 `/v1` 作为 `ANTHROPIC_BASE_URL`，`ANTHROPIC_MODEL` 取 `--model`（默认 `mid-model[1m]`），另设 `API_TIMEOUT_MS=300000` 与 `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`。凭据经 stdin 送入，只在容器 shell 内 `export ANTHROPIC_AUTH_TOKEN`；不进 argv、不落盘。`HOME` 与 `CLAUDE_CONFIG_DIR` 都指向容器内 `/tmp/cc-home`。
- 工具面：`--allowedTools Bash Read Write Edit Glob Grep WebFetch WebSearch`；不使用 `--dangerously-skip-permissions`。
- 提示词与 tb 模板一致：`/app/TASK.md` 原文、空行、`Your tools run inside the task container (workdir /app). Complete the task, then reply with a one-line summary.`。
- 计分：与 coco leg 相同，`copy_tests` 后跑任务自带 `bash /app/run-tests.sh`（`TEST_DIR=/tests`），退出码 0 即通过。
- 结果：布局同 `results/<run>/tb/<leg>/<task>/`；`kind` 为 `claude-code`，leg 由别名的完整 slug 组成（默认 `mid-model[1m]` → `claude-code.agw-mid-model-1m`），`--model` 取其他别名时得到对应的 `claude-code.agw-<slug>`。`session.jsonl` 是 CLI 写在 `/tmp/cc-home/projects/-app/` 的 transcript，另有 `agent_output.txt` 与 `agent_stderr.txt`。
- Provider 重试：非零退出命中 provider 标记，或既无最终回复也无工具调用时，清 cell 后按 `--provider-retries`（默认 3）退避重跑；用尽记 `provider_error: true, not_run: true`。
- 可比性：任务与补丁一致；别名不同（Claude leg 用 `mid-model[1m]`，coco legs 用 `mid-model`），工具实现（Claude Code 内置工具与 eval sandbox-tools）、容器内配置与 work-guard 也不同，因此只做题级对照，绝对分不与 coco leg 混合陈述。打过补丁的 cell 仍与上游榜单不可直接横向比较。

全量轮 `cc-20261121a`：15/24；同题 coco mid 16/24、coco long 8/24。`build-tcc-qemu` 与 `security-vulhub-minio` 触及 1800 s 上限（前者测试仍通过），超时 cell 的成绩是下限。失败题同配置复跑（`cc-20261122a`）翻回 4/9，cell 级方差大，一题差距在轮内噪声内。

用法（评测节点的 eval venv；bind mount 内的仓库 `.venv` 不可写）：

    /workspace/coco-eval-venv/bin/python eval/run_tb_claude.py --run-id r1
    /workspace/coco-eval-venv/bin/python eval/run_tb_claude.py --run-id cc-smoke --tasks hello-world --limit 1 --timeout 300

## GAIA 无检索工具说明

agent 没有任何 web/search 工具（沙箱工具只有文件与 shell），所以 GAIA 需要检索的题在所有 leg 上以相同方式失败：绝对数字会低，但leg 间可比。这一点是本轨的设计前提，不是缺陷。

## leg 矩阵

| kind | selection | benchmark |
|---|---|---|
| coco | agw/mid-model | gaia、tb |
| coco | agw/long-term-task | gaia、tb |
| anchor | agw/mid-model | gaia |
| anchor | agw/long-term-task | tb |

anchor leg 只在 gaia 上跑（tb 的 anchor 对照没有意义——模型没有工具时在 tb 上得分为 0，无信息量）。coco leg 跑全部 benchmark。

## Prompt 模板（预注册）

GAIA（coco leg 与 anchor leg 同模板）：

    {GAIA Question 原文}
    Output only the final answer.

terminal-bench（coco leg only，模板预注册）：

    {task.yaml instruction 原文}

    Your tools run inside the task container (workdir /app). Complete the task, then reply with a one-line summary.

## Transcript 归档

coco leg 每任务用独立 `COCO_DATA_HOME`（结果树里的 `data/`），session JSONL 在跑完的当场归档到任务目录（`session.jsonl`）。驱动把共享 `COCO_CONFIG_HOME`（setup-node.sh 建在 /workspace/eval/config-home，持有 config.yaml/credentials.yaml 副本与 eval-code profile）复制成每任务独立的 `<task-dir>/config-home/`，再往副本的 config.yaml 写入 `trace.path`；共享目录因此只读，并发任务不会写同一个事件文件。`--model` 按次指定、不落记忆状态。不使用 `--ephemeral`：持久化正是评测证据链的一部分。

## Ledger 与 trace 分离

`session.jsonl` 是账本：只记提交进对话的内容，一轮一行。`events.jsonl` 是执行 trace：coco-trace 插件订阅总线全部事件，每个事件一行 JSON（`ts, seq, trace_id, kind, detail`），当场 flush。重试、回滚、纠正提示、工具审查这类执行细节不进账本，但全部留在 trace 里。trace 文件落在任务目录（驱动在每任务 config home 里配置），路径写进 `result.json` 的 `trace_jsonl` 字段；没有事件或插件未启用时为 `null`。

## 用法

    # host: sudo rc-service incus start
    bash eval/node/setup-node.sh          # 一次性建节点（幂等，GAIA 需 HF_TOKEN）
    # 之后都在 eval-node 内、repo 根目录：
    uv run --with pyyaml,httpx    python eval/preflight.py     # 每次 uv sync 后的第一条命令
    uv run --with pyyaml,datasets python eval/run_gaia.py --run-id r1
    uv run --with pyyaml,httpx    python eval/run_anchor.py --run-id r1
    uv run --with pyyaml          python eval/run_tb.py    --run-id r1
    python eval/summary.py r1

驱动脚本 CLI（三者一致）：`--run-id --legs a,b --limit N --timeout <sec> --config-home --concurrency`；run_gaia 另有 `--tasks`（task_id 前缀过滤）、`--print-ids`（冻结 GAIA 子集用）与 `--coco`；run_tb 另有 `--tasks`、`--tb-dir` 与 `--coco`。冒烟跑：`--limit 1 --timeout 120`。

## 预检（preflight，跑分前必做）

每次 `uv sync` 之后的第一条命令，也是任何跑分的前置门禁：

    uv run --with pyyaml,httpx python eval/preflight.py

三项检查，任一失败即非零退出并打印原因：

1. 驱动用到的 profile（`agent`、`eval-code`）都能被 `coco explain -p <profile>` 解析；
2. `coco-sandbox-tools` 已安装在 coco 所在的 venv（`uv pip show`）——workspace 的 `uv sync` 会移除 editable 安装；
3. 对 legs.yaml 里配置的每个模型发一次 1-token completion 探针，429/quota 直接判失败。

`setup-node.sh` 在 config home 完整时会自动跑一次；手工 `uv sync` 后必须自己再跑。跳过预检才是浪费：2026-11-15 这类环境回归（sandbox tools 被 `uv sync` 移除、provider 周额度耗尽）一天内烧掉了三整轮验证。

## 验证矩阵（机制验证，非跑分）

改 driver、trace 或 loop 之后，先用最小矩阵验证管道与事件机制，通过后再跑完整 30 题。固定 8 次运行，约 15-20 分钟（并发 2）：

| # | leg | task（前缀） | 覆盖 |
|---|---|---|---|
| 1 | coco.agw-mid-model | 04a04a9b | 42 次调用 + correction（round_limit） |
| 2 | coco.agw-mid-model | a1e91b78 | 多工具批次 + ask 拒绝 |
| 3 | coco.agw-mid-model | 5d0080cb | 格式类失败（数字归一化） |
| 4 | coco.agw-mid-model | 4b650a35 | 2 次调用的指令陷阱 |
| 5 | coco.agw-mid-model | 48eb8242 | 检索型 + 429 断崖样本 |
| 6 | coco.agw-long-term-task | 04a04a9b | long 镜像：correction |
| 7 | coco.agw-long-term-task | a1e91b78 | long 镜像：ask 拒绝 |
| 8 | coco.agw-long-term-task | 48eb8242 | long 镜像：检索型 |

    uv run --with pyyaml,datasets python eval/run_gaia.py --run-id v \
      --legs coco.agw-mid-model --tasks 04a04a9b,a1e91b78,5d0080cb,4b650a35,48eb8242 --timeout 300
    uv run --with pyyaml,datasets python eval/run_gaia.py --run-id v \
      --legs coco.agw-long-term-task --tasks 04a04a9b,a1e91b78,48eb8242 --timeout 300

矩阵覆盖 tool.started/finished、review allow/ask、correction、空回复、格式失败与检索型任务的完整事件形态；它验证机制与管道，不产出可引用的分数。

## 中止语义

驱动对 provider 层面的故障采取“停而不是耗”：

- **quota 信号**：任务的 coco stderr（或已记录的 error）命中 `429` / `usage limit` / `quota` / `QuotaExceeded` 时整轮中止：不再拉起新任务，排队中的任务记为 not-run（`result.json` 的 `not_run: true`，`error: "run aborted: provider quota"`），驱动非零退出。anchor leg 在 POST 返回 HTTP 429 时同样中止。429 通常意味着周额度耗尽（实测原文 "weekly, resets in 1d 6h"），继续跑只会把剩余队列烧成空答案。
- **空输出门禁**：`coco chat` 以 0 退出、stdout 为空、stderr 无错误时，按 `error: "empty output"` 记账，不再记成“空预测”；同一 leg 连续两次空输出即停止该 leg（其他 leg 继续产出对照数据，`error: "leg aborted: empty output"`）。这条门禁让 provider 空回复在第二个任务就暴露，而不是跑完后从一批空答案里反推。

### Provider errors

provider 故障不是测试结果。cell 的 `events.jsonl` 以 `ERROR` 事件收尾、且 `detail.category` 属于 provider 故障（`provider`：超时与连接错误；`server`：上游 5xx）时，整个 cell 重跑同一 leg/task，不计分：

- 每次重跑前清掉该 cell 的 `workspace`、`data`、`config-home`、`result.json`、`session.jsonl`、`events.jsonl`，保留运行目录；退避 15s × 次数、上限 120s。
- `--provider-retries` 控制重跑次数，默认 5；quota 不在此列，429 / 退出码 75 仍按上面的中止语义处理。
- 重跑用尽后写 `provider_error: true`、`not_run: true`、`score: false`，`error` 记最后一次 provider 原文与尝试次数；summary 单列 `provider error (not scored)`，不计为计分失败，也不触发空输出门禁。
- anchor leg 同理：httpx 传输错误与 HTTP 5xx 用相同退避重试，HTTP 429 仍中止。
- 每轮跑完打印一行 `provider retries: N, exhausted cells: M`。

## results/ 布局

    eval/results/<run-id>/
      gaia/<leg>/<task-id>/{workspace/, data/, config-home/, result.json, session.jsonl, events.jsonl}
      tb/<leg>/<task-id>/{workspace/, data/, config-home/, result.json, session.jsonl, events.jsonl}
      summary.md

result.json 公共字段：`run_id, benchmark, kind(coco|anchor|claude-code), leg, model, task_id, prediction, score, seconds, timeout, error`；GAIA 附加 `level, question, prompt, expected`；tb 附加 `test_exit_code, test_output_tail`；coco leg 附加 `session_jsonl, trace_jsonl`。因中止而没跑的任务额外带 `not_run: true`（断点续跑时这类结果会被重跑，不当作已完成）。

## 依赖

脚本只声明 stdlib + pyyaml + httpx；GAIA 加载加 datasets（`uv run --with` 注入，不进仓库依赖面）。sandbox-tools 的依赖面见 eval/sandbox-tools/pyproject.toml（coco-api + anyio，与 coco-tools 同构）。

## 沙箱工具

eval/sandbox-tools 是 eval-only 的 uv 可安装发行版（`uv pip install -e eval/sandbox-tools`），经 `[project.entry-points."coco.plugins"]` 以名字 `sandbox` 进 assembly。工具（read_file / write_file / edit_file / grep / glob / run_command / task）的名字、参数 schema、截断上限、read_only 标志与内置工具完全一致，但每次执行都走 `docker exec` 进任务容器（`COCO_SANDBOX_CONTAINER` 指名），锚定 /app；容器内 shell 是 POSIX sh。工具失败即 raise，由 loop 转成结果文本——与内置工具同一契约。

`run_command` 的 timeout 与 background 语义也与内置一致：前台默认 60s、上限 180s，超时保留已产生的 stdout/stderr 并提示改用 background=true；后台任务的日志、退出码与包装进程 pid 落在容器 `/tmp/coco-jobs`，用 `task` 工具查状态/日志/停止/列表，teardown 随会话标记一并清理该目录。

## 工作守卫与超时上限

`work-guard` 是 `agent`、`code`、`eval-code` 三个 profile 的默认插件；`eval-code.yaml` 由 setup-node.sh 写入共享 config home。守卫默认阈值：连续无进展 2 轮提醒、3 轮停止，单一 `(tool, args)` 重复 3 次提醒、5 次停止，轮数预算在 `max_rounds` 的 0.8 处提醒，实际耗时 600s 提醒、900s 停止（后者要求已有无进展连续轮）；提醒只给一次，之后由 capilogue 收尾。后台任务运行期间不触发实际耗时提醒。

工具的前台上限默认 180s，可经 config 调整：内置工具用 `tools.timeout_cap`，沙箱工具用 `sandbox.timeout_cap`。调高上限只放宽前台调用，后台任务不受该上限约束。

## 模型行为漂移（2026-11-24）

同一 prompt、config 与框架代码下，`mid-model` 的输出风格在 11-20 与 11-24 之间变了：`gaia-20261120a` 首跑 30 个答案只有 1 个多行/markdown，`gaia-20261124a` 有 19/30。例：`023e9d44` 旧答 `8`（对），新答 `**$8.00**\n\n- I-40 …`（错）。因此 18/30 与 3/30 是两个模型行为的测量，跨轮比较（包括 CC 与 coco 的 tb 对照）必须同窗口重跑；`--legs` 与 `--new` 之外的框架差异不能单独解释分数变化。

## Driver v2（tb-20261113b 起）

首轮（tb-20261113）之后修了 driver 的三处测量缺陷，数字以 v2 为准：

- 题面经 `/app/TASK.md`（GAIA：工作区 `TASK.md`）进入 agent，stdin 只发一行提示——`coco chat` 一行一 turn，多行题面在 v1 被拆成 20-33 个 turn，烧掉时间预算。
- 测试阶段以镜像自己的 WORKDIR 为 cwd（`docker inspect`），不再强制 `-w /app`；astropy 类任务与裸任务各自正确。
- `max_test_timeout_sec` 下限 600s；判分阶段超时不再炸掉整个 run；已有 result.json 的任务跳过（断点续跑）。

### v3 追加：/tests 延迟进容器

测试目录改为判分前一刻才 `docker cp` 进容器——agent 与判分共用同一文件系统，先行的 `/tests` 就是一本可读的答案册（v2 里 mid 的 security-vulhub 由此"通过"）。`run-tests.sh` 仍在 /app 可见，与官方 harness 约定一致。

### v3 追加：mid-model 的 reasoning 预算

`agw/mid-model` 在三处 eval config home（容器 /workspace/config-home、/workspace/config-home-agent，host ~/.config/coco/config.yaml）带 `params.max_tokens: 16384`（reasoning 预算余量，防 reasoning 吃满预算产出空正文），自第三轮跑分起生效。

### v4 追加：会话隔离与 legs 过滤（2026-11-24）

- `--new`：每个计分 cell 用全新 data home。`gaia-20261120a` 的 28/30 个 mid cell 在二次 `coco chat` 时续用了上一轮 transcript，导致 mid 的 18/30 是两次尝试的混合；修复后的 `gaia-20261124a` 60/60 cell 单 turn。
- `--legs`：`drive()` 重新 `load_legs()` 丢弃了 main 的过滤结果，flag 实际从不生效（`gaia-20261124a` 因此跑了 60 cell 而不是 30）。`26106b7` 把过滤后的 coco selection 随 config 传入。
