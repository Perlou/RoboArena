# RoboArena

机器人策略评测平台：训练一个神经仿真器（动作条件的世界模型），在里面评估机器人策略，
并检验这种评估与真实仿真器里的结果是否一致。平台之上提供大模型应用层（模型网关、带权限与结果校验的 Agent、
自动化 AI 评测以及领域小模型的 LoRA 微调与量化部署），设计见架构文档第 16 节。

当前进度见 [docs/PROGRESS.md](docs/PROGRESS.md)：数据管线、策略库、大模型应用层（A1–A3）与在线服务（M5a）已完成，下一步为 M3 神经仿真器与 M4 一致性分析。
需求、架构与实验计划见 [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md)、[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)、[docs/PLAN.md](docs/PLAN.md)。

## 快速开始

```bash
uv sync
uv run pytest

# 用玩具任务走一遍评测流程
export ROBOARENA_QUICK=1
uv run roboarena info
uv run roboarena data build      # 演示 + 仿真器内采集，校验、切分、算指纹
uv run roboarena data suite
uv run roboarena policy add --name random --backend random
uv run roboarena eval run --policy random
uv run roboarena eval leaderboard
```

## 目前的结果

17 个策略在真实仿真器里的成功率（PushT，50 个固定的初始状态，本机 M1 Max 实测；完整的表与区间见进度文档）：

| 策略 | 成功 | 成功率 | 95% Wilson 区间 |
| --- | --- | --- | --- |
| `bc`（行为克隆，164 条演示，20000 步） | 23/50 | 0.460 | [0.330, 0.596] |
| `bc-step10000`（训练到一半的快照） | 16/50 | 0.320 | [0.208, 0.458] |
| `dp`（Diffusion Policy） | 10/50 | 0.200 | [0.112, 0.330] |
| `bc-demos50`（只用 50 条演示） | 9/50 | 0.180 | [0.098, 0.308] |
| `random`（随机动作） | 0/50 | 0.000 | [0.000, 0.071] |

> 📌 待回填：策略排序的秩相关、可信视野、延迟，来自 M4 之后的 `roboarena report`。

大模型应用层在统一 ChatML 渲染路径（Ollama 原样补全，本机 M1 Max 实测；完整明细与 McNemar 检验见 [docs/PROGRESS.md](docs/PROGRESS.md)）：

| 套件 / 指标 | C1 `qwen7b` 零样本（4.7 GB） | C2 `qwen15b` 零样本（3.1 GB） | C3 `qwen15b` 6-shot（3.1 GB） | C5-r1 `1.5B LoRA Q4`（986 MB） | C5-r2 `1.5B LoRA-R2 Q4`（986 MB） |
| --- | --- | --- | --- | --- | --- |
| `toolcall` 全部完全匹配（288 例×3） | 0.955 [0.924, 0.973] | 0.799 [0.749, 0.841] | 0.858 [0.813, 0.893] | **0.896** [0.855, 0.926] | 0.885 [0.843, 0.917] |
| `toolcall` `seen` / `heldout` / `handwritten` | 0.972 / 0.972 / 0.903 | 0.796 / 0.815 / 0.778 | 0.861 / 0.917 / 0.764 | 1.000 / 0.843 / 0.819 | 0.963 / 0.926 / 0.708 |
| `toolcall` 延迟 p50 / p95（ms） | 696 / 1162 | 438 / 702 | 437 / 673 | **339 / 503** | 343 / 502 |
| `task` 多步任务完成率（52 例×3） | 0.885 [0.770, 0.946] | — | — | 0.731 [0.597, 0.832] | **0.808** [0.681, 0.892] |
| `task` 用例总耗时 p50 / p95（ms） | 2586 / 12240 | — | — | 886 / 1823 | **763 / 1708** |

PushT 上的完整流程（本机 M1 Max）：

```bash
C="--config configs/local.toml"
uv run roboarena data build $C       # 数据集：演示 + 加噪重放 + 随机游走，约 2.5 分钟（首次会下载约 8 MB 演示）
uv run roboarena data suite $C       # 评测集：50 个固定的初始状态
uv run roboarena train zoo $C        # 策略库：行为克隆及其变体、Diffusion Policy、随机策略
uv run roboarena eval run --all $C   # 在真实仿真器里评测全部策略
uv run roboarena eval leaderboard $C
uv run roboarena data rollouts $C    # 把策略自己的回合记录下来，供世界模型训练
uv run roboarena data build $C --set data.name=full --set 'data.rollouts=["zoo"]'   # 并入策略回合的数据集
```

大模型应用层（Agent、AI 评测与领域小模型微调，需先启动本机 `ollama serve`）：

```bash
C="--config configs/local.toml"
uv run roboarena chat --model qwen7b $C                                    # 终端交互 Agent（只读/带确认写操作 + 数字校验）
uv run roboarena aieval run --suite toolcall --model qwen7b $C             # 单步工具调用评测（288 条用例）
uv run roboarena aieval run --suite task --model qwen7b $C                 # 多步 Agent 任务评测（52 条用例）
uv run roboarena aieval report --suite toolcall $C                         # 汇总报告与 McNemar 配对检验
uv sync --extra tune                                                       # 安装 LoRA 微调依赖（transformers、peft）
uv run roboarena tune corpus $C                                            # 构建防泄漏微调语料
uv run roboarena tune train --corpus workspace/corpora/toolcall $C         # LoRA 微调 Qwen2.5-1.5B-Instruct
uv run roboarena tune export --run <运行编号> $C                            # 合并并导出 F16 / Q4_K_M 到 Ollama
```

在线服务、令牌管理与延迟基准（M5a）：

```bash
C="--config configs/local.toml"
uv run roboarena token create --name ops --role write $C                   # 签发可写令牌（明文只显示一次）
uv run roboarena token list $C                                             # 查看已签发令牌
uv run roboarena serve --host 127.0.0.1 --port 8000 --auth on $C           # 启动服务（/docs、/metrics、/api/*、/ws/teleop）
uv run roboarena bench --steps 100 --warmup 10 $C                          # 测量仿真步进与 PNG 编码延迟分布
```

训练中断后可以续训：`uv run roboarena train policy --resume <运行编号>`；`train zoo` 重新运行会跳过已有的策略。
