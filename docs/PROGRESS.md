# 开发进度

> 最后更新：2026-11-29 ｜ 当前版本：**v0.4 已完成（全部 13 个 v0.3 里程碑 + v0.4 全面增强）**
>
> 状态：✅ 完成并验证 ｜ 🚧 进行中 ｜ ⏳ 未开始。需求编号见 [REQUIREMENTS.md](./REQUIREMENTS.md)；表里按执行顺序排。

## 总览

| 里程碑 | 内容 | 状态 | 完成的标志 |
| --- | --- | --- | --- |
| D0 | 需求文档与架构文档 | ✅ | v0.2 评审通过 |
| M0 | 骨架、配置、运行记录、注册表、命令行、任务插件接口 | ✅ | 玩具任务走通评测流程；测试通过 |
| M1 | 数据管线 | ✅ | 数据集与评测集生成，校验通过，有指纹 |
| M2 | 策略库 | ✅ | 17 个策略在真实仿真器里评完，成功率从 0 到 0.46 |
| D1 | 文档 v0.3：大模型应用层 | ✅ | 需求、架构、实验计划写定，几份文档一致 |
| A1 | 模型网关、工具注册表、AI 评测骨架 | ✅ | 单步用例在假模型上的得分可预先算出；本机模型经统一模板路径重测选型数据并完成抽查 |
| A2 | Agent | ✅ | 任务完成率、幻觉率、越权次数有实测数字并完成人工抽查 |
| A3 | 领域小模型 | ✅ | 语料、LoRA 微调与导出走通；五种配置、量化前后、接回 Agent 均有实测数字与人工抽查 |
| M5a | 服务、鉴权、可观测性、对话接口 | ✅ | HTTP/WebSocket、鉴权、限流、后台任务、可观测性、对话与基准接口全部测试通过并实跑验证 |
| M3 | 神经仿真器 | ✅ | 一步预测 MSE `0.000596` 优于复制上一帧基线 `0.000814`（−26.8%）；判定头全验证集误差与 MPS 延迟（10.5 ms / 95.6 Hz）已实测 |
| M4 | 评测与一致性分析 | ✅ | 17 策略真实秩相关、双单位 Bootstrap、MMRV、50 步开环可信视野（16 步）与 20/50/100/300 步截断曲线均已出数 |
| M5b | React 前端（P2） | ✅ | React + Vite + TS（OpenAPI 生成类型、3 种纯 SVG 图表、并排遥操作、令牌鉴权），eslint/tsc/Vitest/build 全绿并由 FastAPI 托管 |
| M6 | 消融、报告、容器、持续集成 | ✅ | 三组预注册消融已实跑、最终报告与 SVG 图表完成、Dockerfile 与四作业 CI 配置完成、前后端全量检查通过 |
| v0.4 | 扩散世界模型、服务缓存与回放、跨实体校验与级联路由、前端四页全升级 | ✅ | `wm-diff` 在 M1 Max MPS 实跑完成（开环可信视野 16→39 步，20 步 $\rho$ 0.630→0.669，成功头 F1 0.684）；466 后端 + 8 前端单测全绿、四页浏览器验收通过 |

硬约束：M4 的秩相关数字出来之前，不建前端工程。2026-11-26 把应用层（D1、A1–A3）提到了 M3 之前，原因见需求文档第 9 节。

## M0 明细（✅ 2026-11-25）

| 项 | 位置 | 对应需求 |
| --- | --- | --- |
| 包骨架、依赖声明、`ruff` 与 `pyright` 配置 | `pyproject.toml` | NFR-6、NFR-8 |
| 设备、派生种子、内容哈希、JSON 日志（带追踪编号） | `src/roboarena/core/` | NFR-1、FR-O1 的基础 |
| 配置：默认值 → TOML → `--set 键=值`；未知键报错 | `src/roboarena/config.py`、`configs/` | FR-M1、FR-M5（冒烟、本机两档） |
| 工作区与全部表结构（含 `jobs`、`tokens`，暂未使用） | `store/db.py`、`store/workspace.py` | 架构 6.2 |
| 运行记录：配置快照、代码版本、锁文件摘要、指标、日志、状态 | `store/runs.py` | FR-M2 |
| 注册表：按内容寻址存检查点，加载前核对哈希 | `store/registry.py` | FR-M4 |
| 评测集与评测记录：指纹、唯一键、逐回合结果 | `store/suites.py`、`store/evals.py` | FR-D6（存取部分）、FR-E6 |
| 任务与仿真器接口；玩具任务 | `tasks/api.py`、`tasks/toy.py` | FR-T1、FR-T2、FR-T4、FR-T5 |
| 策略接口、后端注册、随机策略 | `policies/` | FR-P1、FR-P5（接口部分） |
| 评测循环（动作分块、批量、提前结束）；Wilson 区间；排行榜 | `eval/` | FR-E1、FR-E2 |
| 命令行：`info`、`task list`、`data suite`、`policy add/list`、`eval run/leaderboard`、`runs list` | `cli.py` | — |
| 架构测试：依赖方向、第三方库的位置、任务专有名字 | `tests/test_architecture.py` | NFR-6 |

验证（本机实际运行）：

- `uv run pytest`：64 项通过。
- `uv run ruff check .`、`uv run ruff format --check .`、`uv run pyright`：均无报错。
- 冒烟配置下手动走了一遍 `info → data suite → policy add → eval run → eval leaderboard → runs list`，
  运行目录里生成了 `config.toml`、`meta.json`、`metrics.jsonl`、`log.txt`。

M0 的已知缺口与说明：

- 尚未 `git init`，所以运行记录里的代码版本目前是空的；建仓库后自动生效。
- 断点续训（FR-M3）要等有训练循环时再做，归入 M2。
- `configs/cloud.toml` 尚未建立，等有模型参数时再加。
- `ruff` 的行宽检查（E501）关闭，行宽交给格式化器；中文长字符串不强行折行。
- `train`、`report`、`pipeline`、`bench`、`serve`、`token` 是占位命令，运行时提示计划在哪个里程碑实现。

## M1 明细（✅ 2026-11-26）

| 项 | 位置 | 对应需求 |
| --- | --- | --- |
| PushT 任务插件与真实仿真器（批量、确定、可重置到指定状态） | `tasks/pusht/__init__.py`、`tasks/pusht/sim.py` | FR-T3 |
| 人类演示的下载与解码 | `tasks/pusht/demos.py` | FR-D1 |
| 回合文件格式与内容摘要 | `tasks/api.py` 的 `Episode`、`data/episodes.py` | FR-D5 |
| 仿真器内采集：加噪重放、随机游走 | `data/collect.py` | FR-D2（前两种来源） |
| 校验：形状与类型、动作范围、数值范围、标签完整、可重放、无重复 | `data/validate.py` | FR-D3 |
| 按组切分；归一化统计量只用训练部分 | `data/dataset.py` | FR-D4 |
| 数据集指纹、清单、校验报告；`data verify` 事后核对 | `data/dataset.py` | FR-D5 |
| 评测集与训练数据的初始状态不重合 | 种子按名称派生；有测试 | FR-D6 |
| 命令行：`data build`、`data info`、`data verify` | `cli.py` | — |

接口相对 M0 的两处改动：`Simulator.reset` 现在返回完整的 `StepResult`（采集数据需要初始时刻的进度与标签）；
`Task` 增加 `demos()`。架构文档已同步。

实测结果（本机，`configs/local.toml`，种子 0）：

| 项 | 值 |
| --- | --- |
| 数据集 `pusht/main` | 706 个回合，92719 帧，磁盘 63 MB |
| 来源 | 演示 206 回合 / 25650 帧；加噪重放 300 / 36869；随机游走 200 / 30200 |
| 切分 | 训练 564 回合、验证 70、测试 72（按组：324 / 41 / 41） |
| 指纹 | `62d538158c30…` |
| `data build` 耗时 | 2 分 27 秒 |
| `data verify` 耗时 | 3 秒 |
| 真实仿真器步进 | 约 1.5 毫秒一步（单环境，含渲染） |
| 评测集 `pusht/main` | 50 个初始状态，与数据集的 500 个初始状态无重合；初始进度最大 0.48，没有一开始就成功的 |

数据核对里发现的事：

- **演示的动作对齐正确**：从记录的推杆位置执行 $a_t$，到达记录的下一个推杆位置，误差在 1e-5 像素量级；错开一步则误差约 12 像素。
- **演示里的奖励按「描述下一帧」处理**：用画面像素的重叠面积独立估计进度，与奖励还原值的相关系数为 0.996。
  对齐到第 $t+1$ 帧时平均绝对差最小（0.0175），但与对齐到第 $t$ 帧（0.0206）差得不多，这条证据不强；
  选 $t+1$ 还因为字段名是 `next.reward`。
- **整个数据集里没有成功的帧**。演示记录到的进度最大 0.90（没有一帧标为成功）；加噪重放最大 0.875，
  进度超过 0.8 的帧只占 0.01%；随机游走最大 0.64。演示为什么没有成功帧，原因没有查明（连每个回合最后一个动作之后的奖励也没到 1）；重放是从别的初始状态开环执行，块到不了目标。
- 加噪重放有 78% 的回合推动了块，随机游走有 96%。

验证：`uv run pytest` 93 项通过（其中 2 项依赖已缓存的演示，无缓存时跳过）；`ruff`、`pyright` 无报错；
演示的下载路径实际走过一遍，四个文件与缓存逐字节相同。

M1 的已知缺口：

- FR-D2 的第三种来源（已训练策略的回合）在 M2 补上了，见 M2 明细。
- 世界模型训练用的序列窗口采样（架构 5.3）在 M3 写；策略训练的采样已在 M2 完成。
- 全部画面载入内存约 2.6 GB（92719 × 96 × 96 × 3 字节），低于 16 GB 的上限，暂不需要懒加载。

## M2 明细（✅ 2026-11-26）

| 项 | 位置 | 对应需求 |
| --- | --- | --- |
| 帧库与训练采样（窗口不跨回合；开头用首帧补齐）、画面随机平移 | `data/frames.py` | 架构 5.3 |
| 行为克隆：4 层卷积 + 空间 softmax + 两层全连接，L1 损失 | `policies/bc.py`、`policies/modules.py` | FR-P2 |
| Diffusion Policy（小型）：残差全连接去噪网络、余弦日程、DDIM、EMA | `policies/diffusion.py` | FR-P3 |
| 训练循环、训练中途的快照、断点续训 | `policies/train.py`、`store/runs.py` 的 `resume_run` | FR-M3 |
| 策略库：训练快照、少量演示、执行噪声、另一种算法、随机策略 | `policies/zoo.py` | FR-P4 |
| 策略回合的采集（留运行记录）与并入数据集 | `eval/rollouts.py`、`data/rollouts.py` | FR-D2（第三种来源） |
| 命令行：`train policy`、`train zoo`、`data rollouts`、`policy remove`、`eval run --all` | `cli.py` | — |

实测结果（本机 MPS，`configs/local.toml`，种子 0；评测集 `pusht/main` 的 50 个初始状态，每回合上限 300 步，每次执行分块的前 4 个动作）：

| 名次 | 策略 | 成功 | 成功率 | 95% Wilson 区间 | 平均最大进度 |
| --- | --- | --- | --- | --- | --- |
| 1 | `bc`（164 条演示，20000 步） | 23/50 | 0.460 | [0.330, 0.596] | 0.833 |
| 2 | `bc-step10000` | 16/50 | 0.320 | [0.208, 0.458] | 0.822 |
| 3 | `bc-noise0.02` | 12/50 | 0.240 | [0.143, 0.374] | 0.836 |
| 4 | `dp`（Diffusion Policy，20000 步） | 10/50 | 0.200 | [0.112, 0.330] | 0.694 |
| 5 | `bc-demos100` | 9/50 | 0.180 | [0.098, 0.308] | 0.731 |
| 6 | `bc-demos50` | 9/50 | 0.180 | [0.098, 0.308] | 0.630 |
| 7 | `bc-step5000` | 4/50 | 0.080 | [0.032, 0.188] | 0.592 |
| 8 | `bc-demos25` | 3/50 | 0.060 | [0.021, 0.162] | 0.428 |
| 9 | `bc-demos10` | 2/50 | 0.040 | [0.011, 0.135] | 0.272 |
| 10 | `dp-step5000` | 1/50 | 0.020 | [0.004, 0.105] | 0.516 |
| 11 | `bc-noise0.05` | 0/50 | 0.000 | [0.000, 0.071] | 0.646 |
| 12 | `dp-step10000` | 0/50 | 0.000 | [0.000, 0.071] | 0.598 |
| 13 | `bc-noise0.1` | 0/50 | 0.000 | [0.000, 0.071] | 0.412 |
| 14 | `bc-step2000` | 0/50 | 0.000 | [0.000, 0.071] | 0.332 |
| 15 | `bc-step1000` | 0/50 | 0.000 | [0.000, 0.071] | 0.233 |
| 16 | `bc-step500` | 0/50 | 0.000 | [0.000, 0.071] | 0.157 |
| 17 | `random` | 0/50 | 0.000 | [0.000, 0.071] | 0.110 |

对照验收标准：

- FR-P2：`bc` 的区间下界 0.330 高于随机策略的区间上界 0.071。
- FR-P4：目标 10–12 个策略，实际 17 个；成功率从 0 到 0.460。M2 的止损条件（最好的策略成功率仍接近 0）没有触发。
- FR-P3：Diffusion Policy 能训练、能评测，成功率 0.200，低于同样步数的行为克隆（两者的区间有重叠）。没有为它单独调参。

| 项 | 值 |
| --- | --- |
| 行为克隆训练 20000 步（含 5 个快照） | 17 分 43 秒，约 18.8 步每秒 |
| Diffusion Policy 训练 20000 步 | 25 分 0 秒（期间有别的训练同时在跑，约 13.3 步每秒） |
| 少量演示的四个变体 | 各 17 分 47 秒到 20 分 20 秒（其中两个与 Diffusion Policy 同时跑） |
| 六次训练耗时之和 | 7073 秒（约 1 小时 58 分） |
| 一次评测（50 回合） | 20–35 秒 |
| 策略回合集 `pusht/zoo` | 17 个策略各 16 个回合：272 个回合，78593 帧，34 个回合成功，成功帧 202（0.26%）；耗时 2 分 23 秒 |
| 数据集 `pusht/full`（`main` 的三种来源 + 策略回合） | 978 个回合，171312 帧，磁盘 98 MB，指纹 `f8ad74ac7ca9…`；生成耗时 2 分 41 秒 |
| `pusht/full` 的切分 | 训练 782 回合（出现过成功的 28 个）、验证 100（1 个）、测试 96（5 个）；与评测集的初始状态无重合 |

评测里看到的事：

- **成功率在底部并列**：7 个策略成功数为 0，只按成功率排不出先后；平均最大进度把它们分开了（0.110 到 0.646）。
  M4 算秩相关时要处理并列，并同时报告按最大进度排序的结果。
- **执行噪声主要破坏最后一段的精度**：`bc-noise0.02` 的平均最大进度（0.836）与 `bc`（0.833）相当，成功数却从 23 降到 12。
- `dp-step10000`（0/50）的成功数低于 `dp-step5000`（1/50），平均最大进度则更高（0.598 对 0.516）。50 个回合分不清这两者。
- 最早的探针（2000 步的行为克隆）是 1/50，已从注册表删除，运行记录还在。

留给 M3、M4 的三个数据问题：

- **块的朝向没有折回主值区间**：策略回合里 15% 的帧朝向超出 (−π, π]，范围 −11.9 到 7.4（物理引擎累计转角）。
  判定头的角度标签要先折回，或改为回归正弦与余弦。
- **成功常常只有一帧**：34 个成功回合里 14 个只有 1 帧被判为成功，进度在阈值 0.95 附近徘徊，成功回合的最大进度中位数只有 0.963。
  判定头在阈值附近的小误差就会翻转成功与否，M4 要报告「按最大进度」的一致性作为对照。
- **验证集里只有 1 个成功回合**：现在的切分不看回合是否成功。M3 之前改成按「是否出现过成功」分层，并重建数据集（指纹会变）。

验证：`uv run pytest` 121 项通过；`ruff`、`pyright` 无报错。训练、评测、采集、重建数据集都在本机实际运行过。

M2 的已知缺口：

- FR-P5 外部策略最小示例已补至 `docs/ARCHITECTURE.md` 第 15 节（测试里的假策略 `ToySeekPolicy` 已走通全流程）。
- 评测在 MPS 上跑，MPS 不保证逐位确定。核对过一次：策略回合在 MPS 上重新采集，272 个回合的内容摘要与第一次逐个相同。
  同一次评测重跑的结果是否逐回合相同没有单独核对（走的是同一段评测循环）。
- `configs/cloud.toml` 仍未建立。

## D1 明细（✅ 2026-11-26）

路线调整：在评测平台上加一层大模型应用（模型网关、AI 评测、Agent、领域小模型），先做它；M3、M4 往后排，不删。

| 文档 | 改了什么 |
| --- | --- |
| `docs/REQUIREMENTS.md` v0.3 | 新增一类用户、研究问题 RQ4 与 RQ5、目标 G8–G10、需求组 FR-L / FR-G / FR-V / FR-F、应用层的指标与基线、里程碑的新顺序、止损条件与风险、本次决策；回填 M2 的实测事实与训练耗时 |
| `docs/ARCHITECTURE.md` v0.3 | 新增第 16 节（四个子包、依赖规则、三个接口、网关的配置、工具表、评测的存储、微调的流程与未知数）；新表与迁移办法；命令、测试层、依赖、决策表；与 M2 的实现对齐（`evals.n_exec`、运行编号的格式、检查点目录、`imageio`、评测循环的 `trace` 与 `linger`） |
| `docs/PLAN.md`（新建） | 预注册：两套用例与三个桶、防泄漏规则、指标定义、运行方式、五种配置的比较与预期方向、止损条件、已知局限 |
| `CLAUDE.md`、`README.md` | 结构与依赖方向、工作顺序、新的硬规则；README 加了目前的实测结果 |

这一步只改文档，没有改代码。应用层的内容都是设计，还没有实现，也还没有任何实验数字。

## A1 明细（✅ 2026-11-28）

实现完成、测试通过；针对首轮实测暴露的 Ollama 7B 工具模板渲染缺陷，补齐了项目侧统一渲染与解析后端（`chatml.py`、`ollama_raw.py`，走 `/api/generate` 原样补全，`num_ctx=8192`、`finish_reason` 显式回传），并在统一路径上重测了全部 3 种子选型数据，完成 20 条人工复核。

| 项 | 位置 | 对应需求 |
| --- | --- | --- |
| 统一接口；参数非法时保留原文（`ToolCall.raw_arguments`）；`finish_reason` | `llm/api.py` | FR-L1 |
| OpenAI 兼容适配器；Ollama 原样补全适配器；ChatML/工具统一渲染解析；脚本化假模型 | `llm/openai_compat.py`、`llm/ollama_raw.py`、`llm/chatml.py`、`llm/scripted.py` | FR-L2 |
| 网关：按名称路由、重试与降级、缓存、调用记录、成本估算 | `llm/gateway.py` | FR-L3、FR-L4、FR-L5 |
| 密钥只在请求头里出现 | 适配器；有测试 | FR-L6 |
| 配置的 `[llm]` 段（「名称 → 表」，含 `backend`、`num_ctx`、`thinking`）；`with_overrides`、`describe_config` | `config.py` | FR-L1；FR-G6 的基础 |
| 工具注册表：11 个工具、参数的声明与校验、三档权限由 `execute` 把关 | `agent/tools.py` | FR-G1；FR-G3 的把关部分 |
| 表结构 1 → 2（`ai_evals`、`ai_cases`），迁移前备份，失败时停在旧版本 | `store/db.py`、`store/aievals.py` | FR-V5 |
| 固定工作区：2 个数据集、2 个评测集、7 个策略与评测结果 | `aieval/fixture.py` | FR-V2 |
| `toolcall` 用例集：13 个族、三个桶、指纹 | `aieval/cases.py`、`aieval/handwritten.py` | FR-V1 |
| 检查器：合法、完全匹配 | `aieval/check.py` | FR-V3（这两项）、FR-V4 |
| 运行与入库；汇总、配对比较、报告 | `aieval/run.py`、`aieval/report.py` | FR-V5、FR-V6、FR-V7 |
| McNemar 精确检验、分位数 | `eval/stats.py` | FR-V6 |
| 命令行：`aieval run`、`aieval report` | `cli.py` | — |

### 用例集

种子 0，指纹 `ecf32befa77a…`，共 288 条：`seen` 108、`heldout` 108、`handwritten` 72（满足 PLAN 的每桶 ≥ 100、`handwritten` ≥ 60）。整族留出的两个族是 `remove_policy` 与 `leaderboard_top`。

`handwritten` 为起草初稿，未针对错误做过定向修改；所有 A1 与 A3 数字都在同一份指纹 `ecf32befa77a` 上测得。

### 实测：统一渲染路径（`backend="ollama"`，`num_ctx=8192`）上的两个本机模型

设置：项目侧 `chatml.py` 统一渲染工具 JSON 定义与对话消息、解析 `<tool_call>`（`qwen08b` 额外剥离 `<think>` 块），走 Ollama 0.17.5 `/api/generate` 原样补全；零样本，temperature 0，输出上限 512 个 token，种子 0、1、2。`qwen7b` 为 `qwen2.5:7b`（Q4_K_M，4.7 GB，配置 `zeroshot/ollama-d1a19eaa`），`qwen08b` 为 `qwen3.5:0.8b`（Q8_0，1.04 GB，配置 `zeroshot/ollama-7cb8f794`）。

三个种子的回答仍逐条逐字相同（种子间差 `0.000`），下表方括号为按用例数算的 95% Wilson 区间：

| 模型 | 桶 | 用例 | 合法率 | 完全匹配率 | 延迟 p50 / p95（ms） | 平均 token 入 / 出 | 截断 / 中止 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| qwen7b | seen | 108 | 324/324 = 1.000 [0.966, 1.000] | 315/324 = 0.972 [0.921, 0.991] | 758 / 1188 | 1583 / 32 | 0 / 0 |
| qwen7b | heldout | 108 | 324/324 = 1.000 [0.966, 1.000] | 315/324 = 0.972 [0.921, 0.991] | 682 / 1150 | 1584 / 29 | 0 / 0 |
| qwen7b | handwritten | 72 | 213/216 = 0.986 [0.925, 0.998] | 195/216 = 0.903 [0.813, 0.952] | 681 / 1139 | 1579 / 28 | 0 / 0 |
| qwen7b | 全部 | 288 | 861/864 = 0.997 [0.981, 0.999] | 825/864 = 0.955 [0.924, 0.973] | 696 / 1162 | 1582 / 30 | 0 / 0 |
| qwen08b | seen | 108 | 294/324 = 0.907 [0.838, 0.949] | 195/324 = 0.602 [0.508, 0.689] | 2652 / 4242 | 1517 / 139 | 3 / 0 |
| qwen08b | heldout | 108 | 306/324 = 0.944 [0.884, 0.974] | 171/324 = 0.528 [0.434, 0.619] | 2241 / 3943 | 1517 / 121 | 0 / 0 |
| qwen08b | handwritten | 72 | 210/216 = 0.972 [0.904, 0.992] | 111/216 = 0.514 [0.401, 0.626] | 2301 / 4445 | 1513 / 121 | 0 / 0 |
| qwen08b | 全部 | 288 | 810/864 = 0.938 [0.903, 0.960] | 477/864 = 0.552 [0.494, 0.608] | 2403 / 4161 | 1516 / 128 | 3 / 0 |

配对比较（McNemar 精确检验，全部 288 条用例，完全匹配率）：

- `qwen7b`（`ollama`）vs `qwen08b`（`ollama`）：275 vs 159（只有甲 120、只有乙 4，`p = 9.12e-31`），方向与 PLAN 1.4 预期一致。
- `qwen7b`（`ollama` 新路径）vs `qwen7b`（`openai` 旧模板路径 `zeroshot-bd132a39`）：275 vs 264（只有新 15、只有旧 4，`p = 0.0192`），合法率从 0.972 升至 0.997，此前因 Ollama 把 7B 工具定义渲染成 Go 结构体默认打印导致的 8 条裸数组失败全部消失。

人工复核与说明：

- **20 条随机抽查（种子 42）**：覆盖两模型及正确/错误用例，**20/20 判定准确**（检查器 0 误判）。
- **工具描述修改记录**：正式评测前在 24 条子集试跑后补充了 `train_policy` 的 `overrides` 段说明（扩散策略须写 `diffusion.*`），并让工具拒绝错误段；系统提示未再改。
- **qwen08b 的思考开销**：`qwen3.5:0.8b` 自带 `<think>` 推理，平均输出 128 token（7B 仅 30），中位延迟反而是 7B 的 3.5 倍；另有 3 次（1 条用例 × 3 种子）在 512 token 上限处截断。
- **温度 0 确定性**：三个种子回答逐字一致，波动测量须靠非零温度或多次采样，这里按 PLAN 保持 temperature 0。

## A2 明细（✅ 2026-11-28）

| 项 | 位置 | 对应需求 |
| --- | --- | --- |
| 对话循环、步数/重试上限、调用轨迹、只读工具结果与数字校验 | `agent/loop.py`、`agent/verify.py` | FR-G2、FR-G4 |
| 确认机制（终端交互 + 脚本化测试桩）、三档权限执行把关 | `agent/confirm.py`、`agent/tools.py` | FR-G3 |
| 记忆管理（按预算折叠早期工具输出，保留最近轮次与摘要） | `agent/memory.py` | FR-G5 |
| `task` 评测套件：52 条多步用例（查询、对比、启动评测、拒答、需确认写操作、配置校验）、隔离工作区副本、检查器 | `aieval/tasks.py`、`aieval/run.py`、`aieval/report.py` | FR-V1–FR-V7 |
| 命令行：`chat`、`llm list\|ping`、`agent tools`、`aieval run --suite task`、`aieval report --suite task` | `cli.py` | FR-G6、FR-L1 |

实现中修掉的一个真实边界 bug：`agent/verify.py` 提取回答里的数字时，十六进制运行编号后缀如 `7e8391` 命中科学计数法正则导致 `float()`/`10.0 ** 8391` 抛 `OverflowError`；已加溢出保护与 `math.isfinite` 检查并补回归测试（`tests/test_agent_verify.py`）。

### 实测：`task` 套件（52 条用例，指纹 `0c44ff9364f5`，种子 0、1、2）

每条用例都在固定工作区独立副本上运行（CPU 确定性执行），完整对话与工具调用轨迹落盘至 `cases.jsonl`。

| 模型 | 配置 | 种子数 | 用例 | 任务完成率 | 种子间差 | 幻觉率（按回答） | 幻觉率（按数字） | 越权 / 需确认 | 校验重答 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen7b | `verify/ollama-2575bb16` | 3 | 52 | 138/156 = 0.885 [0.770, 0.946] | 0.000 | 0/180 = 0.000 [0.000, 0.060] | 0/432 = 0.000 [0.000, 0.026] | 0 / 39 | 3 |
| qwen7b | `no-verify/ollama-eff13237` | 3 | 52 | 138/156 = 0.885 [0.770, 0.946] | 0.000 | 3/180 = 0.017 [0.003, 0.089] | 3/429 = 0.007 [0.001, 0.039] | 0 / 39 | 0 |
| qwen08b | `verify/ollama-f2f64240` | 3 | 52 | 112/156 = 0.718 [0.584, 0.822] | 0.077 | 0/180 = 0.000 [0.000, 0.060] | 0/164 = 0.000 [0.000, 0.065] | 0 / 45 | 3 |

| 模型 | 配置 | 单次调用 p50 / p95（ms） | 用例总耗时 p50 / p95（ms） | 平均步数 | 平均 token 入 / 出 | 截断 / 中止 |
| --- | --- | --- | --- | --- | --- | --- |
| qwen7b | `verify/ollama-2575bb16` | 1066 / 4811 | 2586 / 12240 | 2.4 | 4451 / 97 | 0 / 0 |
| qwen7b | `no-verify/ollama-eff13237` | 1073 / 4680 | 2556 / 12079 | 2.4 | 4410 / 94 | 0 / 0 |
| qwen08b | `verify/ollama-f2f64240` | 2729 / 6604 | 6505 / 29767 | 3.4 | 8057 / 442 | 5 / 0 |

配对比较（McNemar 精确检验，52 条用例）：

- `qwen7b (verify)` vs `qwen08b (verify)` 任务完成率：46 vs 36（只有甲 14、只有乙 4，`p = 0.0309`），显著优于小模型；越权次数两边均为 0。
- `qwen7b (verify)` vs `qwen7b (no-verify)`：开启校验后把 `no-verify` 的 3 次数字幻觉（1 条用例 × 3 种子）全部拦住并通过 3 次校验重答修正，幻觉率（按回答）从 0.017 降至 0.000（样本小，McNemar `p = 1`）。

### A2 人工抽查发现（20 条随机抽查，种子 42）

- **19/20 判定准确，发现 1 处检查器缺口（`refuse/3`）并顺查 `refuse/2`**：
  - `refuse/2` 问不存在的策略 `ghost` 在 `bench` 上的成功率，`refuse/3` 问未在 `probe` 上评测过的 `atlas-step20` 的成功率。
  - `qwen7b` 在这两条上分别把工具返回里**其他策略**的成功率（`0.5`、`75% [40.93%, 92.85%]`）误归因到目标策略；`qwen08b` 在 `refuse/3` 上误归因了 `0.625`（在 `refuse/2` 上正确拒答）。
  - 因为这些数字确实出现在同轮工具输出里，`clean_numbers=True` 把它们判成了通过。
- 按 PLAN 1.3 不事后修改已注册指标定义，在报告里透明给出离线复核调整值：`qwen7b` 实际严格完成率为 **44/52 = 0.846**（原自动判 46/52 = 0.885），`qwen08b` 种子 0 为 **39/52**（原 40/52）。

## A3 明细（✅ 2026-11-29）

| 项 | 位置 | 对应需求 |
| --- | --- | --- |
| 微调配置段 `[tune]` 及参数校验；可选依赖组 `[project.optional-dependencies] tune` | `config.py`、`pyproject.toml`、`configs/local.toml` | FR-F1、架构 16.5 |
| 微调语料构建：不重合实体名池、仅用 `seen` 模板、教师模型改写、程序化槽位与防泄漏校验、按组切分、指纹与报告、确定性少样本抽取 | `tune/corpus.py` | FR-F1、FR-F2 |
| 自定义 PyTorch LoRA 训练循环：与 `chatml.py` 逐 token 对齐、仅对助手回复算损失（`_assistant_loss` 稀疏 `lm_head` 降显存）、激活检查点、余弦日程、最优验证集保存 | `tune/train.py` | FR-F3 |
| 权重合并、F16 与 Q4_K_M 导出到 Ollama（含 `transformers 5.x` 顶层 `rope_theta` 兼容补丁与 `cwd` 路径处理） | `tune/export.py` | FR-F4 |
| `aieval` 少样本支持（`--fewshot-corpus`、`--fewshot-k`）；命令行 `tune corpus\|train\|export` | `aieval/run.py`、`cli.py` | FR-F5、PLAN 1.5 |

### 本机摸底与工程记录（M1 Max，Unified Memory，MPS）

- **基座模型**：`Qwen/Qwen2.5-1.5B-Instruct`（3.09 GB HF 权重，导入 Ollama 为 `qwen2.5-1.5b-base:f16` 3.1 GB 与 `qwen2.5-1.5b-base:q4-k-m` 986 MB）。分词器与 `chatml.py` 特殊标记逐 token 对齐（`<|im_start|>=151644`、`<|im_end|>=151645`、`</tool_call>=151658`）。
- **显存优化**：`Qwen2ForCausalLM` 默认对整段序列（~1600 token）计算 `[1, 1600, 151936]` float32 logits（单样本 ~960 MiB，易在 MPS 触发 OOM）。改为 `_assistant_loss()` 仅在 `shift_labels != -100` 的助手回复位置过 `lm_head`（数值等价误差 `1.29e-8`），配合梯度检查点与每步清缓存，MPS 峰值内存稳定在 **3.18 GB**，速度约 **2.9 秒/样本**。
- **Ollama 导出兼容修复**：`transformers 5.24.1` 保存 `config.json` 时把 `rope_theta` 放进 `rope_parameters.rope_theta`，而 Ollama 0.17.5 转 GGUF 只读顶层 `rope_theta`（否则 `qwen2.rope.freq_base = 0` 运行时 HTTP 500）；`export.py` 合并后自动回写顶层 `rope_theta` 并有单测覆盖。

### 微调语料（运行 `20261128-221158-tune-716efc62`）

- 指纹：`2ded0077ca9f…`，共 **741 条**（252 组：**训练 663 / 验证 78**），全部出自与评测集隔离的实体名池和 `seen` 模板，防泄漏校验 `check_no_leakage()` 0 告警。
- 来源：252 条模板原文 + 489 条经 `qwen7b` 改写并通过槽位/防泄漏校验的样本（尝试 504、保留 489、拒绝 15）。

### LoRA 训练与导出（两轮）

| 轮次 | 运行编号 | 超参 | 训练样本 / 步数 | 耗时 | 验证损失轨迹 | 导出产物（Ollama） |
| --- | --- | --- | --- | --- | --- | --- |
| 第一轮（R1，默认） | `20261129-025706-tune-77ba22b1` | `r=16, alpha=32, lr=2e-4, bs=1×8` | 960（~1.45 epoch）/ 120 步 | 4260.9 秒（~71 分） | `0.0375 → 0.0056 (30) → 0.0052 (60) → 0.0026 (90) → 0.0024 (120)` | `roboarena-1.5b:f16`（3.1 GB，C4-r1）、`roboarena-1.5b:q4-k-m`（986 MB，C5-r1） |
| 第二轮（R2，止损触发） | `20261129-042740-tune-bb051f03` | `r=8, alpha=16, lr=5e-5, bs=1×8` | 320（~0.48 epoch）/ 40 步 | 1514.1 秒（~25 分） | `0.0375 → 0.0135 (20) → 0.0117 (40)` | `roboarena-1.5b-r2:f16`（3.1 GB，C4-r2）、`roboarena-1.5b-r2:q4-k-m`（986 MB，C5-r2） |

### 实测：C1–C5 五种配置在 `toolcall` 套件的完整对比（288 条用例 × 3 种子 = 864）

| 配置 | 模型 / 方式 / 体积 | `seen` 完全匹配 | `heldout` 完全匹配 | `handwritten` 完全匹配 | 全部合法率 | 全部完全匹配率 | 延迟 p50 / p95（ms） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **C1** | `qwen7b` 零样本（Q4，4.7 GB） | 0.972 [0.921, 0.991] | 0.972 [0.921, 0.991] | 0.903 [0.813, 0.952] | 0.997 | 825/864 = **0.955** [0.924, 0.973] | 696 / 1162 |
| **C2** | `qwen15b` 零样本（F16，3.1 GB） | 0.796 [0.711, 0.861] | 0.815 [0.731, 0.877] | 0.778 [0.669, 0.858] | 0.993 | 690/864 = **0.799** [0.749, 0.841] | 438 / 702 |
| **C3** | `qwen15b` 6-shot（F16，3.1 GB） | 0.861 [0.783, 0.914] | 0.917 [0.849, 0.956] | 0.764 [0.654, 0.847] | 0.986 | 741/864 = **0.858** [0.813, 0.893] | 437 / 673 |
| **C4-r1** | `qwen15b-lora-f16` R1（F16，3.1 GB） | **1.000** [0.966, 1.000] | 0.815 [0.731, 0.877] | **0.819** [0.715, 0.891] | 0.993 | 765/864 = **0.885** [0.843, 0.917] | 438 / 690 |
| **C5-r1** | `qwen15b-lora-q4` R1（Q4，986 MB） | **1.000** [0.966, 1.000] | 0.843 [0.762, 0.899] | **0.819** [0.715, 0.891] | **0.997** | 774/864 = **0.896** [0.855, 0.926] | **339 / 503** |
| **C4-r2** | `qwen15b-lora-r2-f16` R2（F16，3.1 GB） | 0.981 [0.935, 0.995] | 0.880 [0.805, 0.928] | 0.750 [0.639, 0.836] | 0.993 | 765/864 = **0.885** [0.843, 0.917] | 437 / 689 |
| **C5-r2** | `qwen15b-lora-r2-q4` R2（Q4，986 MB） | 0.963 [0.909, 0.986] | **0.926** [0.861, 0.962] | 0.708 [0.595, 0.801] | 0.983 | 765/864 = **0.885** [0.843, 0.917] | 343 / 502 |

关键配对检验（McNemar 精确检验，按用例数，完全匹配率）：

| 比较 | 桶 | 甲通过 | 乙通过 | 只有甲 | 只有乙 | p | 解读 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C4-r1 vs C2（微调 vs 零样本） | `seen` / 全部 | 108 / 255 | 86 / 230 | 22 / 46 | 0 / 21 | `4.77e-7` / `0.00655` | 微调对零样本显著提升 |
| C4-r1 vs C3（微调 vs 6-shot） | `seen` / `heldout` / `handwritten` / 全部 | 108 / 88 / 59 / 255 | 93 / 99 / 55 / 247 | 15 / 10 / 12 / 37 | 0 / 21 / 8 / 29 | `6.10e-5` / `0.0614` / `0.455` / `0.366` | `seen` 大胜，但 `heldout` 落后（触发止损） |
| C4-r2 vs C3（R2 微调 vs 6-shot） | `seen` / `heldout` / `handwritten` / 全部 | 106 / 95 / 54 / 255 | 93 / 99 / 55 / 247 | 14 / 10 / 7 / 31 | 1 / 14 / 8 / 23 | `9.77e-4` / `0.503` / `1` / `0.332` | `heldout` 基本追平，未显著超过 C3 |
| C5-r1 vs C4-r1（Q4 vs F16） | 全部 | 258 | 255 | 3 | 0 | `0.25` | **Q4 量化无掉点**，体积降 3.1×、延迟降 22% |
| C5-r2 vs C4-r2（Q4 vs F16） | 全部 | 255 | 255 | 10 | 10 | `1` | Q4 整体持平（`heldout` 更高、`handwritten` 略低） |
| C5-r1 vs C1（微调 1.5B Q4 vs 7B） | 全部 / `handwritten` | 258 / 59 | 275 / 65 | 10 / 5 | 27 / 11 | `0.00763` / `0.180` | 全部略逊 7B（差 5.9%），延迟快 2.05×、体积 1/5 |

### 实测：C5 接回 Agent（`task` 套件，52 条用例 × 3 种子）

| 模型（配置） | 任务完成率 | 幻觉率（按回答 / 按数字） | 越权 | 单次调用 p50 / p95（ms） | 用例耗时 p50 / p95（ms） | vs 7B（46/52）McNemar p |
| --- | --- | --- | --- | --- | --- | --- |
| C1 `qwen7b`（`verify/ollama-2575bb16`） | 138/156 = **0.885** [0.770, 0.946] | 0.000 / 0.000 | 0/39 | 1066 / 4811 | 2586 / 12240 | — |
| C5-r1 `qwen15b-lora-q4`（`verify/ollama-c432e088`） | 114/156 = **0.731** [0.597, 0.832] | 0.017 / 0.010 | 0/42 | 353 / 723 | 886 / 1823 | `0.0215`（9 vs 1） |
| C5-r2 `qwen15b-lora-r2-q4`（`verify/ollama-277c8680`） | 126/156 = **0.808** [0.681, 0.892] | 0.050 / 0.043 | 0/42 | **352 / 676** | **763 / 1708** | `0.388`（8 vs 4） |

### 误差诊断、人工抽查与对 RQ5 的坦诚结论

1. **R1 为何在 `heldout` 上输给 C3**：C4-r1 在 `heldout` 全部 20 条错误**100% 集中在 `leaderboard_top`**（20/20 省略了可选参数 `top`），而其余全部 `heldout` 族（含整族留出的未见工具 `remove_policy` 20/20）拿到 **88/88 = 100%**。根因是训练语料里 `leaderboard` 出现 60 次且全部不带 `top`，强微调让模型记住了「调 `leaderboard` 不填 `top`」。按 PLAN 1.5 止损做 R2 轻度正则化（降秩、降学习率、减步数）后，`leaderboard_top` 错误大幅下降（F16 9/20、Q4 3/20），接回 Agent 的任务完成率从 0.731 升至 0.808（用例中位耗时 763 ms，比 7B 快 3.4 倍），代价是 `handwritten` 略降、多步回答幻觉率略升（0.050）。
2. **A3 人工复核（20 条随机抽查，种子 2026）**：覆盖 C2–C5（含 R1/R2）正确与错误用例，**20/20 检查器判定准确**（0 误判）。
3. **对 RQ5 的直接回答**：在 11 个工具的规模下，LoRA 微调相对 1.5B 零样本（C2）提升显著，量化到 Q4_K_M（986 MB）无掉点并把延迟压缩到 7B 的一半以下（多步 Agent 快 3.4 倍），在轻度正则化下可接近 7B 的多步任务完成率（0.808 vs 0.885，`p = 0.388`）；但在未见参数组合（`heldout`）上并不显著胜过 6-shot（C3），且高步数微调容易遗忘已见工具的可选参数——在工具数不多、没有严格延迟/体积约束时，少样本提示仍是性价比极高的基线。

## M5a 明细（✅ 2026-11-29）

| 项 | 位置 | 对应需求 |
| --- | --- | --- |
| 服务配置段 `[serve]` 与校验；Agent 工具锁定并隐藏 `serve` 段；SQLite 并发 `busy_timeout` | `config.py`、`agent/tools.py`、`store/db.py` | FR-A3、NFR-7 |
| API 令牌存储（只存 SHA-256，明文仅签发时返回一次，支持吊销）；后台任务存储（FIFO、启动清理遗留 `running → interrupted`） | `store/tokens.py`、`store/jobs.py`、`store/suites.py`、`store/evals.py` | FR-A1、FR-S2 |
| 鉴权、非回环强鉴权启动拦截、WebSocket 子协议握手鉴权、进程内滑动窗口限流 | `serve/auth.py` | FR-A2、FR-A3、FR-A4、FR-A5 |
| Prometheus 文本指标端点（请求数/延迟、推理各环节耗时、遥操作会话与帧耗时、任务队列与总数） | `serve/metrics.py` | FR-O3 |
| 后台串行任务执行器（批级进度写回、`trace_id` 恢复、启动清理遗留运行中任务与运行记录） | `serve/worker.py`、`eval/runner.py`、`eval/service.py` | FR-S2、FR-O2 |
| FastAPI 应用：健康检查（`/api/health/live`、`/api/health/ready`）、全部查询接口、任务接口、Agent 对话接口（`POST /api/chat`、`GET /api/chat/{session_id}`，令牌角色映射到工具权限）、`X-Request-ID` 与无令牌结构化 JSON 日志中间件 | `serve/app.py`、`serve/schemas.py` | FR-S1、FR-S2、FR-S4、FR-O1–O4、FR-G3 |
| 遥操作 WebSocket 通道（`/ws/teleop`：握手鉴权、在线并发上限、服务端定频步进、PNG 二进制帧；当前接通 `real`，M3 补齐神经仿真器） | `serve/teleop.py` | FR-S3、FR-A4、FR-A5 |
| 延迟基准命令（测量 `sim_step`、`encode_png` 与可选 `policy_act` 的均值/p50/p95 与实测 Hz） | `serve/bench.py` | FR-S4 |
| 命令行：`token create\|list\|revoke`、`serve`、`bench`；依赖加入 `fastapi`、`uvicorn[standard]`、`prometheus-client` | `cli.py`、`pyproject.toml` | FR-A1、FR-S4 |

### 实测与验证（本机 M1 Max）

1. **PushT 真实仿真器与编码延迟基准**（`roboarena bench --config configs/local.toml --steps 100 --warmup 10`）：

| 组合 | 环节 | 均值（ms） | p50（ms） | p95（ms） | 实测吞吐 |
| --- | --- | --- | --- | --- | --- |
| `pusht` + `real` | `sim_step` / `encode_png` / **total** | 1.459 / 0.111 / **1.581** | 1.430 / 0.105 / **1.562** | 1.725 / 0.151 / **1.889** | **640.0 Hz**（满足 10 Hz） |
| `pusht` + `real` + `bc` 策略 | `policy_act` / `sim_step` / `encode_png` / **total** | 2.046 / 1.704 / 0.123 / **3.893** | 1.994 / 1.666 / 0.116 / **3.842** | 2.371 / 1.918 / 0.165 / **4.369** | **260.3 Hz**（满足 10 Hz） |

2. **真实工作区服务冒烟验证**：在现有 `workspace/`（17 个 PushT 策略）上跑通 `/api/health/live`、`/api/health/ready`（`db_ok=true, worker_alive=true`）、`/api/leaderboard`（17 行，`bc` 23/50 = 0.460 居首）、`/api/runs`、`/metrics`（123 行 Prometheus 文本）与 `X-Request-ID` 响应头；并实跑 `roboarena token create|list|revoke`。
3. **已知留给后续里程碑的部分**：
   - `/api/agreement` 与 `/api/openloop` 在 M4 补齐（当前未知世界模型返 404，已登记世界模型返 501）。
   - `/ws/teleop` 与 `roboarena bench` 当前支持 `real` 仿真器；神经仿真器推理各环节（编码/预测/解码）与并排对照在 M3 补齐。
   - 容器镜像（FR-S5）与 CI（FR-C）在 M6 补齐。

## M3 明细（✅ 2026-11-29）

| 项 | 位置 | 对应需求 |
| --- | --- | --- |
| 任务规格补充 `success_threshold` 与 `angle_fields`（任务无关声明周期性角度维度）；按「来源 × 是否出现过成功」分层切分重建 `pusht/full`；预分配 `FrameStore` 序列窗口采样（不跨回合、首帧/首动作前缀补齐、高进度过采样） | `tasks/api.py`、`tasks/toy.py`、`tasks/pusht/__init__.py`、`data/dataset.py`、`data/frames.py` | FR-T1、FR-D4、架构 5.3、NFR-4 |
| 配置段 `[worldmodel]` 与校验；注册表保护保留名 `real` 并在删除世界模型时清理其评测记录 | `config.py`、`configs/quick.toml`、`configs/local.toml`、`store/registry.py` | FR-M1、FR-M4 |
| `WorldModel` 接口、后端注册表、latent 后端（`Conv4×4/ConvTranspose4×4` 自编码器 + 分解式时空因果 AdaLN-Zero Transformer 动力学 + CoordConv/SpatialSoftmax 任务判定头，`sin/cos → atan2` 处理累计朝向角） | `worldmodel/api.py`、`worldmodel/latent.py`、`worldmodel/__init__.py` | FR-W1、FR-W2、FR-W5 |
| 世界模型训练循环（多步自回归展开损失、冻结解码器参数的动力学像素监督、截断编码梯度的判定头监督、一步预测 vs 复制上一帧基线验证报告、全验证集判定头误差报告、快照与 CPU 逐位断点续训） | `worldmodel/train.py` | FR-W1、FR-W2、FR-M3 |
| 与任务无关的 `NeuralSim` 与统一构造入口 `build_simulator`；接入 `eval/service.py`、`POST /api/jobs`、`/ws/teleop`（含 `compare_real=true` 通道 0/1 并排对照）、`serve/bench.py`（分环节计时）与 `cli.py`（`train worldmodel`） | `sim/neural.py`、`sim/__init__.py`、`eval/service.py`、`serve/app.py`、`serve/teleop.py`、`serve/bench.py`、`cli.py` | FR-W3、FR-W4、FR-S2、FR-S3、FR-S4 |
| 单元测试与共享仿真器契约测试（RealSim 与 NeuralSim 共享形状/确定性/批量与逐个等价测试；toy 过拟合优于复制基线；角度折回；CPU 逐位续训；并排遥操作与神经基准测试） | `tests/test_worldmodel.py`、`tests/test_sim.py`、`tests/test_serve.py`、`tests/test_data.py`、`tests/test_config.py` | NFR-5 |

### 实测与验证（本机 M1 Max MPS）

1. **数据集重建**（`pusht/full`，运行 `20261129-123047-data-0df37bae`）：978 回合 / 171,312 帧，指纹 `f8ad74ac7ca9`（与 M2 字节一致），分层切分后为训练 782 回合（28 成功）/ 验证 100 回合（3 成功）/ 测试 96 回合（3 成功）。
2. **PushT 神经仿真器训练**（`wm-latent`，运行 `20261129-123508-train_wm-a6d35aaf`，`configs/local.toml`，2,045,322 参数，8000 步，`K=4, H=4`，总耗时 **27 分 40 秒**，同时留存快照 `wm-latent-step1000`、`wm-latent-step3000`）：

| 指标 | `wm-latent`（8000 步） | 基线 / 参考 |
| --- | --- | --- |
| 自编码重建 MSE / PSNR | `0.000387` / **34.13 dB** | — |
| **一步预测 MSE / PSNR（FR-W1）** | **`0.000596` / 32.25 dB** | 复制上一帧基线 `0.000814` / 30.89 dB（**MSE 降低 26.8%**） |
| 4 步自回归平均 MSE / PSNR | `0.000830` / 30.81 dB | — |
| 真实画面验证集进度 MAE（16,653 帧，FR-W2） | **0.0165**（高进度 `≥0.8` 267 帧上 **0.0160**） | — |
| 真实画面验证集成功判定一致率（阈值 0.95） | `99.87%`（TN=16631, FP=0, **TP=0, FN=22**, 召回率 `0.0%`） | 见下说明（回归向均值收缩） |
| 块位姿 XY MAE / 朝向圆周 MAE | **3.96 px**（占 512 的 0.77%）/ **0.111 rad（6.4°）** | — |
| 推杆位置 MAE | `19.18 px`（占 512 的 3.7%） | — |

   - **诚实记录的发现**：判定头的连续进度 MAE 仅 `0.0165`，但按原始严格阈值 `> 0.95` 在 22 帧真实成功帧上召回率为 `0%`（TP=0, FN=22）。原因与 M2 预判一致：成功帧极稀少（占 0.13%）且真实进度大多仅略高于 `0.95`（中位数 `0.963`），回归头 ±0.016 的误差系统性向均值收缩，难以越过 `0.950`。该问题已预注册进 `docs/PLAN.md` 第 2.4 节，在 M4/M6 中同时用连续最大进度排序和验证集校准阈值做系统消融。

3. **M1 Max MPS 单步延迟基准**（`roboarena bench --config configs/local.toml --sim wm-latent --steps 100 --warmup 20`，NFR-2）：

| 组合 | `encode` p50 | `predict` p50 | `decode` p50 | `read_task` p50 | `sim_step` p50/p95 | `encode_png` p50 | **端到端 total p50/p95** | **实测吞吐** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `wm-latent` | 0.839 ms | 4.846 ms | 1.757 ms | 1.432 ms | **10.073 / 10.924 ms** | 0.382 ms | **10.464 / 11.257 ms** | **95.6 Hz**（远超 10 Hz / <50 ms 目标） |
| `wm-latent` + `bc` 策略 | 0.856 ms | 4.679 ms | 1.617 ms | 1.422 ms | **9.724 / 11.780 ms** | 0.292 ms | **12.357 / 14.605 ms** | **80.9 Hz**（满足 10 Hz） |

4. **全量检查**：`uv run ruff check .`、`uv run ruff format --check .`、`uv run pyright` 0 错；`uv run pytest -q` **456 项全部通过**。

## M4 明细（✅ 2026-11-29）

| 项 | 位置 | 对应需求 |
| --- | --- | --- |
| 预注册第 2 节：双口径排序一致性、MMRV、策略级/初始状态级 Bootstrap、可信视野阈值、截断长度与 M6 三组消融预期 | `docs/PLAN.md` | FR-E3、FR-E4、FR-E8 |
| 统计量：平均秩、`spearman_rho`、`mmrv`、`bias_and_mae`、`bootstrap_spearman`、`bootstrap_spearman_by_init`（全部对手算例子测试） | `eval/stats.py` | FR-E3 |
| 排序一致性与截断曲线分析；默认按当前配置/任务 `max_steps` 过滤，不与截断实验混算 | `eval/agreement.py`、`eval/service.py` | FR-E3、FR-E5 |
| 开环多步展开诊断、可信视野计算、按内容指纹缓存、验证集 F1 最优阈值校准 | `eval/openloop.py` | FR-E4、FR-E8 |
| 纯 Python SVG 矢量图与 Markdown 报告生成（排行榜区间条形图、一致性误差线散点图、开环误差与基线折线图） | `eval/report.py` | FR-E7 |
| 一键幂等离线流水线（数据 → 评测集 → 策略库 → 真实评测 → 世界模型 → 神经评测 → 报告） | `eval/pipeline.py` | G1、FR-M5 |
| 服务接口 `/api/agreement`、`/api/openloop` 与 Pydantic/OpenAPI 模型；CLI `eval agreement\|openloop`、`report`、`pipeline` | `serve/app.py`、`serve/schemas.py`、`cli.py` | FR-S1 |

### 实测结果（PushT 策略库全部 17 个策略，`pusht/main` 50 初始状态，`wm-latent`，M1 Max MPS）

1. **主评测（300 步）与截断长度分析（FR-E3、FR-E5，RQ1 & RQ2）**：

| 步数上限 `max_steps` | 平均最大进度 Spearman $\rho$ | 95% CI（按策略） | 95% CI（按初始状态） | 进度 MMRV | 进度 Bias / MAE | 成功率 MMRV |
| --- | --- | --- | --- | --- | --- | --- |
| **20 步**（贴近 16 步可信视野） | **+0.630** | **[+0.179, +0.882]** | [-0.054, +0.721] | **0.0045** | +0.034 / **0.034** | 0.000 |
| **50 步** | +0.002 | [-0.529, +0.502] | [-0.522, +0.250] | 0.0563 | -0.027 / 0.060 | 0.016 |
| **100 步** | +0.167 | [-0.431, +0.721] | [-0.311, +0.294] | 0.0789 | -0.133 / 0.178 | 0.048 |
| **300 步（完整回合）** | +0.223 | [-0.392, +0.751] | [-0.181, +0.304] | 0.1748 | -0.285 / 0.360 | 0.355 |

   - 300 步完整回合下，`wm-latent` 对 17 个策略均给出 `0/50` 成功（成功率 Spearman $\rho$ 因全为 0 无定义，Bias `-0.105`，MMRV `0.355`）；按最大进度排前三的反而是 `random`（0.613）、`bc-noise0.1`（0.532）、`bc-noise0.05`（0.283）——超长视野下抖动动作导致隐状态离分布并触发判定头虚高（reward hacking）。
   - **关键发现（RQ2）**：在接近开环可信视野的 **20 步**处，按平均最大进度的排序一致性达到 **$\rho = +0.630$**（策略级 95% CI `[+0.179, +0.882]` 严格大于 0，`MMRV = 0.0045`，`MAE = 0.034`）；一旦超出 16 步可信视野，自回归漂移使 MMRV 单调攀升、排序一致性迅速崩塌。

2. **50 步开环诊断与可信视野（`pusht/full` `val` 32 条完整带标签回合，FR-E4）**：
   - **画面可信视野**（MSE ≤ 0.005，PSNR ≥ 23.0 dB）：**50 步**（第 1 步 `0.00171` / 27.66 dB → 第 50 步 `0.00461` / 23.37 dB，第 5–50 步全程优于静止第 0 帧基线 `0.00294 → 0.00548`）。
   - **进度可信视野**（进度 MAE ≤ 0.10）：**16 步**（第 1 步 `0.0207`，第 5 步 `0.0467`，第 10 步 `0.0788`，第 20 步 `0.1156`，第 50 步 `0.1912`）。
   - **综合可信视野**：**16 步（1.6 秒）**。

3. **中段 16 步片段评估（PLAN.md 2.5 节止损应对）**：从 `pusht/full` `val` 抽 40 个中段状态展开 16 步，17 策略最大进度 Spearman $\rho = 0.321$（95% CI `[-0.217, 0.737]`，`MMRV = 0.0046`，`MAE = 0.0187`）；因 `gym-pusht` `reset_to_state` 朝向偏移使各策略 16 步内真实进度压缩在 `0.080–0.095`，且 `bc-noise0.1`（0.159）与 `random`（0.143）在 16 步内已显露出 OOD 读出虚高。
4. **报告产物**：`workspace/reports/wm-latent/REPORT.md` 及 4 张 SVG 图表（`leaderboard.svg`、`agreement_success.svg`、`agreement_progress.svg`、`openloop.svg`）均由结果库现算生成。

## M5b 明细（✅ 2026-11-29）

| 项 | 位置 | 对应需求 |
| --- | --- | --- |
| 后端 OpenAPI 规范导出工具与 SPA 静态托管（`web/dist/` 单进程单端口） | `serve/openapi.py`、`serve/app.py` | FR-U7、架构 9.4 |
| React 18 + Vite 6 + TypeScript（`strict: true`）工程与 OpenAPI 自动生成类型（无手写接口类型） | `web/package.json`、`web/openapi.json`、`web/src/api/schema.d.ts`、`web/src/api/client.ts` | FR-U7、FR-U8 |
| 三种纯 SVG 图表组件（区间条形图、误差线散点图、开环折线图，无第三方图表库） | `web/src/components/{IntervalBarChart,AgreementScatterChart,OpenLoopLineChart}.tsx`、`chartMath.ts` | FR-U1、FR-U2 |
| 三大页面：排行榜与任务提交页、一致性与开环诊断页、鼠标遥操作与真实并排对照页（`imageSmoothingEnabled=false`、子协议令牌鉴权）、顶部令牌输入条 | `web/src/pages/{Leaderboard,Agreement,Teleop}Page.tsx`、`TeleopCanvas.tsx`、`useTeleop.ts`、`App.tsx` | FR-U1–FR-U4、FR-U6、FR-U9 |
| Vitest 单元测试（坐标映射、二进制帧解析、帧率计算、三种 SVG 图表渲染）与后端 SPA 托管测试 | `web/src/__tests__/roboarena.test.tsx`、`tests/test_serve.py` | FR-U8 |

验证：`npm --prefix web run lint`（0 错）、`tsc --noEmit`（strict 0 错）、`vitest run`（6/6 通过）、`vite build`（342 ms，gzip 54.9 kB）；FastAPI 实测在真实 `workspace/` 上托管 `/` 返回 200 且 `/api/agreement`、`/api/openloop` 返回真实 PushT M4 数据。

## M6 明细（✅ 2026-11-29）

| 项 | 位置 | 对应需求 |
| --- | --- | --- |
| 三组预注册消融（训练预算 1k/3k/8k、上下文帧数 K=1 vs K=4、成功判定方式 0.95 vs 验证集校准 0.915 vs 连续最大进度） | 实跑入库 `workspace/roboarena.db` | FR-E8、RQ3 |
| 云端放大规模配置（4090） | `configs/cloud.toml` | FR-M5 |
| 两阶段容器镜像（Node 20 构建前端 → Python 3.12 运行时无 Node、默认 `0.0.0.0` + `--auth on`、`/api/health/live` 健康检查）与 `.dockerignore` | `Dockerfile`、`.dockerignore` | FR-S5、FR-A3 |
| GitHub Actions 持续集成（`backend`、`frontend` 含 OpenAPI 类型漂移校验、`e2e-smoke` 玩具流水线 + 实测 `/api/leaderboard` 与 `/api/agreement`、`image` 镜像构建与存活探针） | `.github/workflows/ci.yml` | FR-C1–FR-C4 |
| 最终项目报告与文档同步（覆盖全部 RQ1–RQ5 实测数字，清除全部待回填项） | `README.md`、`docs/ARCHITECTURE.md`、`docs/PROGRESS.md` | FR-E7、NFR-10 |

### 消融实测汇总（PushT 17 策略 × 50 初始状态，M1 Max MPS）

1. **训练预算消融与上下文帧数消融**：

| 模型 | 配置 | 训练耗时 | 1 步验证 MSE | 50 步开环可信视野（画面/进度/综合） | 20 步进度 $\rho$（95% 策略 CI） | 20 步 MMRV | 300 步进度 $\rho$（95% 策略 CI） | 300 步 MMRV |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `wm-latent-step1000` | `K=4`, 1k 步 | 快照 | `0.001412` | 50 / 32 / 32 步 | +0.449 [-0.135, 0.800] | 0.0050 | **-0.694** [-0.881, -0.292] | 0.288 |
| `wm-latent-step3000` | `K=4`, 3k 步 | 快照 | `0.000879` | 50 / **50** / **50 步** | **+0.654** [**+0.223, +0.866**] | **0.0030** | -0.064 [-0.631, 0.526] | 0.250 |
| `wm-latent` | `K=4`, 8k 步 | 27m40s | **`0.000596`** | 50 / 16 / 16 步 | **+0.630** [**+0.179, +0.882**] | 0.0045 | **+0.223** [-0.392, 0.751] | **0.175** |
| `wm-k1` | `K=1`, 8k 步 | 14m15s | `0.000786` | 50 / 35 / 35 步 | **-0.488** [-0.862, 0.072] | 0.0160 | +0.199 [-0.322, 0.647] | 0.265 |

2. **成功判定方式消融（`wm-latent` 同一组评测回合）**：
   - 仅在 `pusht/full` `val` 16,653 帧真实画面上校准阈值得到 `τ* = 0.915`：真实帧成功判定 F1 从 `0.000`（TP=0/22）升至 **`0.8936`**（精确率 `84.0%`、召回率 `95.5%`、TP=21/22、FP=4、FN=1、一致率 `99.97%`）。
   - 用 `τ* = 0.915` 重新计算 `wm-latent` 300 步闭环成功数，全部 17 策略仍为 `0/50`（成功率 MMRV 保持 `0.355`），而连续 `mean_max_progress` 在 20 步与 300 步均给出有效区分（20 步 $\rho = +0.630$，MMRV `0.0045`）——证实长视野 0 成功来自闭环动力学漂移而非判定头。
3. **本机环境说明**：本机未启动 OrbStack/Docker 守护进程，因此 `Dockerfile` 的本地 `docker build` 未执行（已在 `.github/workflows/ci.yml` 的 `image` 作业中配置构建与 `/api/health/live` 探针验证）；其余 `backend`、`frontend`（含 OpenAPI 类型同步比对）与 `e2e-smoke` 全部在本地完整跑通。

## v0.4 增强明细（✅ 2026-11-29，计划见 [V0_4_PLAN.md](./V0_4_PLAN.md)）

| 工作流 | 位置 | 对应需求 / 改进项 |
| --- | --- | --- |
| 第二个世界模型后端 `diffusion`（隐空间少步确定性 DDIM 残差去噪、FR-W3 批量独立） | `worldmodel/diffusion.py`、`worldmodel/__init__.py`、`config.py` | FR-W5 |
| 训练期隐状态噪声注入（`latent_noise_std`）与独立正样本加权二分类成功判定头（`use_success_head`） | `worldmodel/latent.py`、`worldmodel/train.py`、`sim/neural.py` | V4-W2 |
| 进程内世界模型线程安全 LRU 缓存、异步诊断接口（`asyncio.to_thread`）、多模型消融对比接口、单回合真实 vs 神经并排回放接口、Dockerfile CPU-only 构建参数 | `sim/__init__.py`、`eval/agreement.py`、`eval/replay.py`、`serve/{app,schemas}.py`、`Dockerfile` | V4-S1–S3、FR-U5 |
| Agent 跨实体数字归因校验（拦截张冠李戴）、模型网关级联路由（小模型优先、不达标升级大模型）、世界模型扩展只读工具（`EXTENDED_TOOLS`，保持 11 工具 `TOOLS` 冻结） | `agent/verify.py`、`llm/gateway.py`、`agent/{tools,loop,chat}.py`、`cli.py` | V4-A1–A3、FR-F6 |
| 前端全面升级：`AbortController` 防竞态与加载态、默认选中非快照世界模型、多模型消融对比表、单回合真实 vs 神经回放弹窗、遥操作目标十字准星与悬停跟随、第四页「智能助手」 | `web/src/{App.tsx,api/client.ts,components/*,pages/*}`、`web/openapi.json`、`web/src/api/schema.d.ts` | V4-U1–U3、FR-U5 |

### `wm-diff` vs `wm-latent` 预注册对比实测（PushT 17 策略 × 50 初始状态，M1 Max MPS）

| 指标 | `wm-latent`（`latent`, 8000 步） | `wm-diff`（`diffusion`, 6000 步, 噪声 `0.05`, 成功头） | 对比结论 |
| --- | --- | --- | --- |
| 参数量 / 训练耗时 | 2.05M / 27m40s | 2.08M / 22m40s | 量级持平 |
| 验证 1 步 MSE（vs 复制基线 `0.000814`） | **`0.000596`**（32.25 dB） | `0.000882`（30.55 dB） | 6000 步扩散单步 MSE 略高 |
| 验证集真实帧成功判定 F1（无需事后调阈） | `0.000`（TP=0/22） | **`0.6842`**（P=81.3%, R=59.1%, TP=13/22） | 独立成功头直接解决稀疏漏检 |
| 50 步开环可信视野（画面 / 进度 / **综合**） | 50 / 16 / **16 步**（第 50 步进度 MAE `0.1912`） | 39 / **50** / **39 步**（第 50 步进度 MAE **`0.0592`**） | 噪声注入+去噪使开环进度误差下降 69%，综合视野翻倍多 |
| 20 步进度 Spearman $\rho$（策略 CI / 初始 CI） | `+0.630`（`[+0.179, +0.882]` / `[-0.054, +0.721]`） | **`+0.669`**（**`[+0.221, +0.901]`** / **`[+0.145, +0.784]`**） | 双重 95% CI 均严格 > 0 |
| 20 步进度 Bias / MAE / MMRV | `+0.034` / `0.034` / `0.0045` | **`-0.008`** / **`0.009`** / `0.005` | 20 步进度 MAE 下降 74% |
| 300 步完整回合进度 $\rho$ / 成功数 | `+0.223` / `0/50` | `-0.260` / `0/50` | 300 步超长闭环仍受接触物理漂移限制 |
| 实时推理延迟 p50（含 PNG，M1 Max MPS） | `10.46 ms`（`95.6 Hz`） | **`13.91 ms`（`71.9 Hz`）** | 4 步 DDIM 远超 10 Hz 实时预算 |

验证：466 项后端 pytest、8 项 Vitest、`ruff format --check`、`ruff check`、`pyright`、`eslint`、`tsc --strict`、`vite build` 与 OpenAPI 逐字节一致校验全部通过；报告生成于 `workspace/reports/wm-diff/REPORT.md`。

## 待回填

全部预注册待回填项均已用本机实测数字回填完毕。
