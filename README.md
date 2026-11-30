# RoboArena

机器人策略评测平台：训练一个神经仿真器（动作条件的世界模型），在里面批量评估机器人策略，并定量检验神经仿真器给出的策略排序与真实物理仿真器的一致性。平台之上提供完整的大模型应用层（模型网关、带权限把关与数字出处校验的 Agent、自动化 AI 评测套件、以及 1.5B 领域小模型的防泄漏微调与量化部署），并配套 FastAPI 服务、React 看板与双通道并排遥操作。

- 需求与止损条件：[docs/REQUIREMENTS.md](docs/REQUIREMENTS.md)
- 系统架构：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- 预注册实验计划：[docs/PLAN.md](docs/PLAN.md)
- 全部里程碑与 v0.4 实测明细：[docs/PROGRESS.md](docs/PROGRESS.md)（13/13 里程碑 + v0.4 增强已完成；规划见 [docs/V0_4_PLAN.md](docs/V0_4_PLAN.md)）

---

## 核心研究问题与实测结论（RQ1–RQ5）

所有实验均在本机 Apple M1 Max（32 GB 统一内存，无 NVIDIA GPU）上实际运行并留存运行记录，负结果与边界现象均照实报告。

### 1. 策略库与神经仿真器（M1–M3，PushT）

- **数据集**：`pusht/full` 共 **978 个回合、171,312 帧**（人类演示 206 + 加噪重放 300 + 随机游走 200 + 17 策略回合 272），按「来源 × 是否出现过成功」分层切分（训练 782 / 验证 100 / 测试 96，指纹 `f8ad74ac7ca9`）。
- **策略库（17 个策略，`pusht/main` 50 初始状态）**：真实成功率从 `random` 的 `0/50 (0.000)` 拉开到 `bc` 的 `23/50 (0.460, 95% CI [0.330, 0.596])`，`dp`（Diffusion Policy）为 `10/50 (0.200)`；6 次策略训练合计耗时 1 小时 58 分。
- **神经仿真器（`wm-latent`，2.05M 参数，`K=4, H=4`，8000 步耗时 27 分 40 秒）**：
  - **一步预测（FR-W1）**：验证集 MSE **`0.000596`**（**32.25 dB PSNR**），较「复制上一帧」基线（`0.000814` / `30.89 dB`）**降低 26.8%**；自编码重建达 `34.13 dB`。
  - **判定头（FR-W2，16,653 真实验证帧）**：连续进度 MAE **`0.0165`**（高进度 `≥0.8` 帧上 `0.0160`），块位姿 XY MAE `3.96 px`（0.77%），朝向圆周误差 `0.111 rad (6.4°)`。原始严格阈值 `> 0.95` 因回归向均值收缩召回率为 `0%`（TP=0/22），仅在验证集上校准到 `τ* = 0.915` 后 F1 达 **`0.8936`**（召回率 `95.5%`，精确率 `84.0%`，一致率 `99.97%`）。
  - **推理延迟（NFR-2，M1 Max MPS）**：单步 `sim_step` p50 **`10.07 ms`**（`predict 4.85 ms` + `decode 1.76 ms` + `read_task 1.43 ms`），端到端含 PNG 编码 p50 **`10.46 ms`（95.6 Hz）**，远超 `< 50 ms / 10 Hz` 目标。

### 2. 排序一致性与可信视野（RQ1 & RQ2，M4）

在全部 **17 个 PushT 策略 × 50 初始状态**上对比 `real` 与 `wm-latent`：

| 步数上限 `max_steps` | 平均最大进度 Spearman $\rho$ | 95% CI（按策略） | 95% CI（按初始状态） | 进度 MMRV | 进度 Bias / MAE | 成功率 MMRV |
| --- | --- | --- | --- | --- | --- | --- |
| **20 步（贴近可信视野）** | **+0.630** | **[+0.179, +0.882]** | [-0.054, +0.721] | **0.0045** | +0.034 / **0.034** | 0.000 |
| **50 步** | +0.002 | [-0.529, +0.502] | [-0.522, +0.250] | 0.0563 | -0.027 / 0.060 | 0.016 |
| **100 步** | +0.167 | [-0.431, +0.721] | [-0.311, +0.294] | 0.0789 | -0.133 / 0.178 | 0.048 |
| **300 步（完整回合）** | +0.223 | [-0.392, +0.751] | [-0.181, +0.304] | 0.1748 | -0.285 / 0.360 | 0.355 |

- **开环可信视野（50 步验证集诊断）**：画面 MSE 全程 50 步低于预注册阈值 `0.005`（`27.66 → 23.37 dB`，第 5–50 步全程优于静止第 0 帧基线），进度 MAE 在第 **16 步**后超过 `0.10` → **综合可信视野为 16 步（1.6 秒）**。
- **RQ1 & RQ2 结论**：2M 参数轻量确定性世界模型在 **300 步完整回合**下无法直接替代真实仿真器做精确排序（全部策略 0/50 成功，最大进度 $\rho = 0.223$，抖动严重的 `random`/`bc-noise0.1` 在超长视野下将隐状态推离训练分布导致判定头虚高）；但在**可信视野附近（20 步）**，排序一致性显著为正（**$\rho = +0.630$**，95% 策略 CI `[+0.179, +0.882]`，`MMRV = 0.0045`，`MAE = 0.034`），超出可信视野后 MMRV 随步数单调攀升。

### 3. 预注册消融实验（RQ3，M6）

| 消融模型 | 配置 | 1 步验证 MSE | 50 步开环综合可信视野 | 20 步进度 $\rho$（95% 策略 CI） | 20 步 MMRV | 300 步进度 $\rho$ | 300 步 MMRV |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `wm-latent-step1000` | `K=4`, 1k 步 | `0.001412` | 32 步 | +0.449 [-0.135, 0.800] | 0.0050 | **-0.694** | 0.288 |
| `wm-latent-step3000` | `K=4`, 3k 步 | `0.000879` | **50 步** | **+0.654** [**+0.223, +0.866**] | **0.0030** | -0.064 | 0.250 |
| `wm-latent`（基准） | `K=4`, 8k 步 | **`0.000596`** | 16 步 | **+0.630** [**+0.179, +0.882**] | 0.0045 | **+0.223** | **0.175** |
| `wm-k1`（上下文消融） | `K=1`, 8k 步 | `0.000786` | 35 步 | **-0.488** [-0.862, 0.072] | 0.0160 | +0.199 | 0.265 |
| `wm-diff`（v0.4 扩散+噪声+成功头） | `diffusion`, 6k 步 | `0.000882` | **39 步**（进度 50 步） | **+0.669** [**+0.221, +0.901**] | 0.0050 | -0.260 | 0.316 |

- **训练预算**：1k → 3k → 8k 步使一步 MSE、300 步 $\rho$（`-0.694 → -0.064 → +0.223`）与 300 步 MMRV（`0.288 → 0.250 → 0.175`）均单调改善；20 步短视野在 3k/8k 步均达显著正相关（`+0.654` / `+0.630`）。
- **上下文帧数**：去掉历史帧（`K=1`）虽在开环真值动作下 MSE 不错，但闭环策略交互时 20 步排序直接崩塌（`-0.488` vs `+0.630`），300 步 MMRV 恶化至 `0.265`——证明历史上下文对闭环动力学与策略区分至关重要，也表明**开环误差不足以替代闭环排序检验**。
- **成功判定方式**：在真实帧上校准阈值（`0.95 → 0.915`）将判定头 F1 从 `0.000` 提至 `0.8936`，但 300 步闭环成功数仍为 `0/50`，说明长视野瓶颈在动力学漂移而非判定头。

### 4. 大模型应用层与领域小模型（RQ4 & RQ5，A1–A3）

统一 ChatML 渲染路径（Ollama 原样补全，`num_ctx=8192`，本机 M1 Max 实测；完整明细与 McNemar 检验见 [docs/PROGRESS.md](docs/PROGRESS.md)）：

| 套件 / 指标 | C1 `qwen7b` 零样本（4.7 GB） | C2 `qwen15b` 零样本（3.1 GB） | C3 `qwen15b` 6-shot（3.1 GB） | C5-r1 `1.5B LoRA Q4`（986 MB） | C5-r2 `1.5B LoRA-R2 Q4`（986 MB） |
| --- | --- | --- | --- | --- | --- |
| `toolcall` 全部完全匹配（288 例×3） | 0.955 [0.924, 0.973] | 0.799 [0.749, 0.841] | 0.858 [0.813, 0.893] | **0.896** [0.855, 0.926] | 0.885 [0.843, 0.917] |
| `toolcall` `seen` / `heldout` / `handwritten` | 0.972 / 0.972 / 0.903 | 0.796 / 0.815 / 0.778 | 0.861 / 0.917 / 0.764 | 1.000 / 0.843 / 0.819 | 0.963 / 0.926 / 0.708 |
| `toolcall` 延迟 p50 / p95（ms） | 696 / 1162 | 438 / 702 | 437 / 673 | **339 / 503** | 343 / 502 |
| `task` 多步任务完成率（52 例×3） | 0.885 [0.770, 0.946] | — | — | 0.731 [0.597, 0.832] | **0.808** [0.681, 0.892] |
| `task` 幻觉率（按回答）/ 越权次数 | **0.000 / 0** | — | — | **0.000 / 0** | **0.000 / 0** |
| `task` 用例总耗时 p50 / p95（ms） | 2586 / 12240 | — | — | 886 / 1823 | **763 / 1708** |

---

## 快速开始

```bash
uv sync
uv run pytest

# 玩具任务一键冒烟流水线（数据 → 评测集 → 策略库 → 世界模型 → 评测 → 报告）
ROBOARENA_QUICK=1 uv run roboarena pipeline --worldmodel wm-smoke
```

### PushT 完整离线流程（本机 M1 Max）

```bash
C="--config configs/local.toml"
uv run roboarena data build $C
uv run roboarena data suite $C
uv run roboarena train zoo $C
uv run roboarena eval run --all --sim real $C
uv run roboarena data rollouts $C
uv run roboarena data build $C --set data.name=full --set 'data.rollouts=["zoo"]' --force
uv run roboarena train worldmodel --name wm-latent $C
uv run roboarena eval run --all --sim wm-latent $C
uv run roboarena eval agreement --worldmodel wm-latent $C
uv run roboarena eval openloop --worldmodel wm-latent $C
uv run roboarena report --worldmodel wm-latent $C
uv run roboarena bench --sim wm-latent --steps 100 --warmup 20 $C
```

### 在线服务、前端看板与容器部署

```bash
# 构建 React 前端（由 FastAPI 单进程单端口托管在 /）
npm --prefix web ci
npm --prefix web run build

# 启动服务（监听非回环地址时必须 --auth on）
uv run roboarena token create --name ops --role write --config configs/local.toml
uv run roboarena serve --host 127.0.0.1 --port 8000 --auth off --config configs/local.toml

# Docker 构建与运行（挂载已有 workspace/，容器内默认启用令牌鉴权）
docker build -t roboarena .
docker run -p 8000:8000 -v "$PWD/workspace:/workspace" roboarena
```

### 大模型应用层（需启动本机 `ollama serve`）

```bash
C="--config configs/local.toml"
uv run roboarena chat --model qwen7b $C
uv run roboarena aieval run --suite toolcall --model qwen7b $C
uv run roboarena aieval run --suite task --model qwen7b $C
uv run roboarena aieval report --suite toolcall $C
uv sync --extra tune
uv run roboarena tune corpus $C
uv run roboarena tune train $C
uv run roboarena tune export --run <运行编号> $C
```
