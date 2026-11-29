# RoboArena v0.4 改进规划与预注册

> 版本：v0.4 ｜ 日期：2026-11-29 ｜ 基础版本：v0.3（M0–M6、A1–A3 全部完成后）
>
> 本文档将 v0.3 验收中识别出的研究、前端交互、大模型应用层与服务性能改进统一规划为独立的 **v0.4 迭代**，并预先写明验收标准与实验对照口径。

## 1. 版本目标

| 模块 | 编号 | 改进内容 | 验收标准 |
| --- | --- | --- | --- |
| 世界模型 | V4-W1 | **第二个世界模型后端：`diffusion`（FR-W5）**：在隐空间用余弦噪声日程 + 少步确定性 DDIM 对残差 $\Delta z$ 去噪，完全复用 `WorldModel` 协议，不改评测器、服务与前端 | 通过 `test_worldmodel.py` 与 `test_sim.py` 共享契约测试；在 `pusht/full` 上实训 `wm-diff` 并与 `wm-latent` 在同一 17 策略评测集与开环诊断上实测对比 |
| 世界模型 | V4-W2 | **抗漂移与独立成功分类头**：`[worldmodel]` 新增 `latent_noise_std`（多步展开输入隐状态加噪）与 `use_success_head`（判定头增加独立二分类成功头，正样本加权 BCE，向后兼容旧检查点） | 旧 M3 检查点无需迁移即可加载；新模型在真实画面验证集上报告分类头 F1/召回率与闭环对比 |
| 服务与部署 | V4-S1 | **只读世界模型 LRU 缓存 + 非阻塞诊断接口**：`sim` 层按 `(sha256, device)` 缓存只读模型实例；`/api/agreement`、`/api/openloop` 改为 `async` + `asyncio.to_thread` | 重复打开遥操作/评测不重复读盘；接口单测通过 |
| 服务与部署 | V4-S2 | **多模型对比与回合回放接口（FR-U5）**：新增 `GET /api/compare_worldmodels` 与 `GET /api/replay`（同初始状态同步回放 `real` 与神经仿真器逐帧 PNG 与进度曲线） | OpenAPI 自动导出并生成 TS 类型；后端测试通过 |
| 服务与部署 | V4-S3 | **Dockerfile CPU-only 瘦身**：容器构建阶段显式采用 PyTorch CPU-only 源避免拉取冗余 CUDA 运行时 | Dockerfile 配置完整、CI 作业一致 |
| 大模型应用层 | V4-A1 | **跨实体数字归因校验**：在 `agent/verify.py` 增强实体-数值归因检查，识别把策略 A 的成功率安到策略 B 名下的错误（关闭 A2 抽查 `refuse/2`、`refuse/3` 缺口），不破坏既有测试 | 新增专门单测：正确归因判过、跨策略张冠李戴判不过；原有全部 `aieval` 测试全绿 |
| 大模型应用层 | V4-A2 | **小到大模型级联路由（FR-F6）**：`Gateway.complete_cascade()` 先调用轻量小模型，校验失败时自动升级到大模型 | 带脚本化假模型单元测试覆盖命中、升级与统计 |
| 大模型应用层 | V4-A3 | **世界模型扩展只读工具**：保留原有 11 个 `TOOLS` 以不改动 A1–A3 评测指纹，新增 `EXTENDED_TOOLS`（补充 `list_worldmodels`、`worldmodel_agreement`、`worldmodel_openloop`）用于交互对话与 `/api/chat` | 工具校验、只读权限与 `/api/chat` 集成测试通过 |
| 前端（`web/`） | V4-U1 | **修复竞态、加载态与默认模型选择**：`AbortController` 取消过时异步请求、明确加载中骨架提示、默认优先选中主世界模型（非 `-step*` 快照） | 快速切换模型不串数据；不闪现「暂无数据」 |
| 前端（`web/`） | V4-U2 | **遥操作增强**：画布叠画目标动作十字准星 +「悬停跟随」开关（无需按住鼠标拖动） | Vitest 覆盖准星坐标计算；浏览器实机可用 |
| 前端（`web/`） | V4-U3 | **三大新界面**：(1) 一致性页新增「多模型消融对比表」；(2) 排行榜页新增「回合回放对照（FR-U5）」弹窗（逐帧/自动播放）；(3) 新增「智能助手」标签页直连 `/api/chat`（工具轨迹、数字校验状态、确认开关、多轮续接） | OpenAPI 类型 100% 同步，`eslint`、`tsc --strict`、`vitest`、`vite build` 全绿，浏览器实机验收无报错 |

## 2. 预注册实验对照（`wm-diff` vs `wm-latent`）

- 在同一数据集 `pusht/full`（指纹 `f8ad74ac7ca9`）、同一评测集 `pusht/main`（50 初始状态，17 策略，种子 0）上，训练并评测 `wm-diff`（`backend="diffusion"`，`K=4`，`H=4`，`diffusion_steps=20`，`sample_steps=4`，`latent_noise_std=0.05`，`use_success_head=true`，6000 步）。
- 报告统一口径对比：一步验证 MSE/PSNR、真实帧判定头 F1/MAE、50 步开环可信视野、20 步与 300 步闭环 Spearman $\rho$（双单位 95% CI）与 MMRV、以及 M1 Max MPS 单步推理延迟（`roboarena bench --sim wm-diff`）。
- 预期：`wm-diff` 的单步延迟高于确定性 `wm-latent`（4 步 DDIM），但隐空间加噪 + 去噪采样有望改善长视野锐度或 300 步 MMRV；结果无论优劣均照实记录进 [docs/PROGRESS.md](./PROGRESS.md) 与 [README.md](../README.md)。
