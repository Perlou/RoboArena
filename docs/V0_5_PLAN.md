# RoboArena v0.5 长视野闭环神经仿真突破规划与预注册

> 版本：v0.5 ｜ 日期：2026-11-30 ｜ 基础版本：v0.4（`ee21b91`）
>
> 本文档将 v0.4 验收中识别出的「100–300 步长视野闭环漂移与 OOD 读出虚高」核心研究瓶颈规划为 **v0.5 迭代**，并预先写明全部改进项、验收标准与三模型预注册实验对照口径。

## 1. 版本目标

| 模块 | 编号 | 改进内容 | 验收标准 |
| --- | --- | --- | --- |
| 世界模型（`latent`） | V5-W1 | **纯视觉隐空间抗漂移升级**：支持两阶段解耦训练（Stage 1 预训练表征与判定头 + Stage 2 预编码长视野课程展开 `rollout_schedule`）、解除 `readout` 梯度截断（`dynamics_readout_weight`）、与编码器对称的动力学输出软限幅（`latent_bound`）、Scheduled Sampling 与 EMA 权重 | 旧 v0.3/v0.4 检查点零迁移加载；单元测试覆盖两阶段、梯度反传、软限幅与 EMA；在 `pusht/full` 上实训 `wm-latent-v2` 并在 20/50/100/300 步闭环实测对比 |
| 世界模型（`diffusion`） | V5-W2 | **修复扩散后端训练-推理分布失配**：保留 `diffusion_init="zeros"` 兼容旧权重，新增 `diffusion_init="fixed_noise"`（确定性固定噪底 DDIM）与 `diffusion_init="flow"`（Rectified Flow 直线 ODE 采样），均满足 FR-W3 批量独立并支持 `latent_bound` | 单测验证批量/逐个逐位一致与无全零静止退化；实训 `wm-diff-v2` 验证是否解除画面冻住并对比各视野排序一致性 |
| 世界模型（`hybrid`） | V5-W3 | **第三个世界模型后端 `hybrid`（结构化状态-视觉双流）**：严格任务无关（仅依赖 `TaskSpec.label_fields`、`angle_fields` 与 `progress`），推理期零特权（仅从第 0 帧像素编码初始状态 $\hat{s}_0$ 与静态外观 $z_{\text{app}}$），在低维状态空间执行长视野抗漂移动力学（角度强制单位圆归一化）并由跨帧解耦的条件神经渲染器生成锐利画面；Stage 2 支持为训练集无标签回合打伪状态标签 | 通过与 `latent`/`diffusion` 相同的 `WorldModel` / `NeuralSim` 契约测试与 `test_architecture.py`；实训 `wm-hybrid` 在 `pusht/main` 20/50/100/300 步全视野实测对比 |
| 运行时与诊断 | V5-S1 | **无监督循环一致性漂移监测与可选流形重投影**：`NeuralSim` 新增 `track_drift`（计算 $d_{\text{cycle}}(t)=\|z_t - \text{encode}(\text{decode}(z_t))\|_{\text{RMSE}}$）与 `reencode_every` 消融开关，不破坏 `Simulator` 协议与 FR-W3 批量独立性 | `test_sim.py` 验证漂移分非负有限及重投影批量独立性 |
| 评测与回放 | V5-E1 | **长视野开环诊断与漂移/状态曲线**：`openloop` 支持 100 步及以上视野，逐步骤记录 `cycle_drift` 与归一化 `state_mae`，向后兼容旧缓存 JSON | `test_eval.py` 覆盖新字段与旧缓存兼容；产出 50 步与 100 步开环对比数据 |
| 评测与回放 | V5-E2 | **并排回放逐帧漂移诊断**：`replay_episode` 返回与帧对齐的 `neural_drift`，支持最高 150 步并排对比 | 后端接口单测通过 |
| 服务与前端 | V5-U1 | **API、OpenAPI 与 React 诊断视图联动**：`/api/openloop`、`/api/replay` 暴露 `cycle_drift` / `state_mae` / `neural_drift`；一致性页新增「循环漂移」与 50/100 步视野切换、多模型对比表补充成功率 $\rho$；回放弹窗实时展示当前帧漂移分 | OpenAPI 逐字节一致、`eslint`、`tsc --strict`、`vitest`、`vite build` 全绿 |
| 3D 仿真环境 | V5-T1 | **第二个真实机器人任务 `armpush`（MuJoCo 3D 桌面机械臂推块）**：基于官方 `mujoco>=3.2` 单包，3-DOF 龙门位置伺服机械臂 + 6-DOF 刚体木块 + 动态随机目标 + 96×96 斜俯视阴影渲染 + 内置三阶段 3D 脚本专家演示 | 通过 `test_tasks.py` 全套契约测试与 `test_architecture.py` 依赖隔离检查；在 `armpush/full` 上实测 11 策略库与 `wm-arm-latent` / `wm-arm-hybrid` 排序一致性 |
| 遥操作与部署 | V5-T2 | **多任务与 3D 动作实时遥操作 + 无头 Linux CI/Docker**：`/ws/teleop` 支持按 `task` 切换与任意动作维；前端支持任务下拉切换与 3D Z 轴实时滑块/滚轮微调；CI 与 Dockerfile 集成 `libosmesa6` + `MUJOCO_GL=osmesa` | 后端与前端测试覆盖多任务切换与 3D 动作向量校验；浏览器实机验证 3D 遥操作 |
| 前端焕新 | V5-U2 | **React 控制台视觉与交互全面重构**：零新增 npm 依赖，重塑科研工程美学设计体系（磨砂毛玻璃顶栏、SVG Logo、可折叠锁形令牌弹层、排行榜名次徽章与内联数据条、图表渐变与柔性网格、深色双屏监视器舞台、现代滚动对话台） | `eslint`、`tsc --strict`、`vitest`、`vite build` 全绿，浏览器实机视觉验收无报错 |

## 2. 预注册实验对照（`wm-latent-v2`、`wm-diff-v2`、`wm-hybrid` vs `wm-latent`、`wm-diff`）

全部实验均在本机 Apple M1 Max（32 GB）上，基于同一数据集 `pusht/full`（指纹 `f8ad74ac7ca9`）与同一评测集 `pusht/main`（50 初始状态，17 策略，种子 0，`n_exec = 4`）执行：

1. **`wm-latent-v2`**（`backend="latent"`，`two_stage=true`，Stage 1 `6000` 步 + Stage 2 `15000` 步，`rollout_schedule=[4, 8, 12]`，`scheduled_sampling_max=0.25`，`dynamics_readout_weight=0.5`，`latent_bound=4.0`，`latent_noise_std=0.05`，`use_success_head=true`，`ema=0.995`）。
2. **`wm-diff-v2`**（`backend="diffusion"`，`diffusion_init="flow"`，`two_stage=true`，Stage 1 `4000` 步 + Stage 2 `10000` 步，`rollout_schedule=[4, 8]`，`dynamics_readout_weight=0.5`，`latent_bound=4.0`，`latent_noise_std=0.05`，`use_success_head=true`，`sample_steps=4`，`ema=0.995`）。
3. **`wm-hybrid`**（`backend="hybrid"`，`two_stage=true`，Stage 1 视觉感知与跨帧条件渲染 `8000` 步 + Stage 2 低维状态动力学 `30000` 步，`rollout_schedule=[4, 8, 16]`，`scheduled_sampling_max=0.25`，`latent_noise_std=0.03`，`pseudo_label_unlabeled=true`，`use_success_head=true`，`ema=0.995`）。

统一报告口径：
- 验证集一步 MSE/PSNR、真实帧判定头 MAE/F1；
- 50 步与 100 步开环可信视野与 `cycle_drift`；
- `max_steps ∈ {20, 50, 100, 300}` 闭环成功率与平均最大进度双口径 Spearman $\rho$（双单位 95% CI）、MMRV、Bias/MAE；
- M1 Max MPS 单步推理延迟（`roboarena bench`）；
- 额外消融：在 `wm-latent-v2` 上测试周期性流形重投影（`reencode_every`）对 300 步 OOD 策略虚高的影响。

所有结果无论正负均照实记录进 [docs/PROGRESS.md](./PROGRESS.md) 与 [README.md](../README.md)。

## 3. 3D 机械臂推块 `armpush` 预注册闭环实测（V5-T1）

- **配置**：[configs/armpush.toml](../configs/armpush.toml)，评测集 `armpush/main`（40 初始状态，150 步上限，`n_exec = 4`，种子 0），数据集 `armpush/full`（200 条脚本专家演示 + 150 条加噪重放 + 100 条随机游走 + 11 策略 × 12 回合）。
- **策略库（11 个策略）**：`random`、`bc`（含 `step500/1000/2000/5000`、`demos25/50`、`noise0.03/0.08`）、`dp`（含 `step5000`），先在真实 MuJoCo 中跑完基准。
- **双世界模型对照**：在 `armpush/full` 上实训 **`wm-arm-latent`**（两阶段 `latent v2`）与 **`wm-arm-hybrid`**（`hybrid` 双流），统一对比 20/50/150 步闭环排序一致性（成功率 + 最大进度双口径 $\rho$/CI/MMRV）、50/100 步开环可信视野与 `cycle_drift`、以及 M1 Max MPS 单步推理延迟。
