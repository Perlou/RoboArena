"""配置：dataclass 默认值 → TOML 文件 → 命令行的 键=值 覆盖，后者覆盖前者。

未知的键直接报错，避免拼错的配置项被悄悄忽略。
"""

from __future__ import annotations

import copy
import inspect
import os
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

from roboarena.core.device import is_quick
from roboarena.core.errors import ConfigError
from roboarena.core.hashing import canonical_json, sha256_text


@dataclass
class WorkspaceConfig:
    root: str = "workspace"


@dataclass
class TaskConfig:
    name: str = "pusht"


@dataclass
class DataConfig:
    name: str = "main"  # 数据集的名称
    n_demos: int = -1  # 用多少条任务自带的演示；-1 表示全部，0 表示不用
    n_replay: int = 300  # 演示动作加噪、从随机初始状态重放的回合数
    replay_noise: float = 0.03  # 噪声标准差占动作范围的比例；每个回合在 0 到 2 倍之间取一个强度
    n_random_walk: int = 200  # 随机游走的回合数
    random_walk_steps: int = 150  # 每个随机游走回合的步数
    val_frac: float = 0.1
    test_frac: float = 0.1
    batch: int = 16  # 采集时并行的回合数
    rollouts: list[str] = field(default_factory=list)  # 并入哪些策略回合集（roboarena data rollouts 生成）


@dataclass
class RolloutConfig:
    """策略回合集：让已登记的策略在真实仿真器里跑，记录下来当训练数据（主要给世界模型用）。"""

    name: str = "zoo"
    policies: list[str] = field(default_factory=list)  # 空表示当前任务的全部策略
    per_policy: int = 16  # 每个策略跑多少个回合
    extra_steps: int = 10  # 成功之后再多记录几步


@dataclass
class PolicyConfig:
    """可训练策略的结构与训练参数。行为克隆用 [policy] 段，Diffusion Policy 用 [diffusion] 段。"""

    obs_frames: int = 2  # 输入的历史帧数
    chunk: int = 8  # 一次预测的动作个数
    width: int = 32  # 卷积通道数的基数
    hidden: int = 512  # 全连接层宽度
    n_demos: int = -1  # 用训练集里的多少条演示；-1 表示全部
    steps: int = 20000
    batch: int = 128
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup: int = 500  # 学习率线性升温的步数，之后余弦衰减到 0
    aug_shift: int = 4  # 训练时画面随机平移的最大像素数；0 表示不做
    log_every: int = 100
    eval_every: int = 1000  # 每隔多少步算一次验证损失并保存续训检查点
    val_batches: int = 20
    snapshots: list[int] = field(default_factory=list)  # 在这些步数把当时的权重另存并登记成独立的策略
    ema: float = 0.0  # 权重的指数滑动平均；大于 0 时登记的是平均后的权重。扩散模型一般要开
    diffusion_steps: int = 100  # 只对 Diffusion Policy 有效：训练时的加噪步数
    sample_steps: int = 10  # 只对 Diffusion Policy 有效：采样时 DDIM 走几步


@dataclass
class ZooConfig:
    """策略库：一组水平不同的策略。roboarena train zoo 按它训练并登记。"""

    diffusion: bool = (
        False  # 是否另外训练一个 Diffusion Policy（名称 dp，按 [diffusion] 段的 snapshots 留快照）
    )
    base: str = "bc"  # 用全部演示训练的那个策略的名称；其余策略的名称由它派生
    n_demos: list[int] = field(default_factory=list)  # 另外用更少的演示各训练一个
    exec_noise: list[float] = field(
        default_factory=list
    )  # 给 base 的动作加噪声，各登记一个；标准差占动作范围的比例


@dataclass
class WorldModelConfig:
    """神经仿真器（世界模型）的结构与训练参数（M3）。"""

    backend: str = "latent"  # 后端名称（当前支持 latent、diffusion、hybrid）
    dataset: str = ""  # 训练用的数据集名称；空表示用 data.name
    context_frames: int = 4  # 预测下一帧时回看的历史帧数 K
    rollout_steps: int = 4  # 训练时多步自回归展开的步数 H
    latent_channels: int = 32  # 自编码器隐特征图通道数
    ae_width: int = 32  # 自编码器卷积基础通道数
    d_model: int = 192  # 隐空间因果 Transformer 宽度
    n_heads: int = 4  # 注意力头数
    n_layers: int = 4  # Transformer 层数
    readout_hidden: int = 128  # 任务判定头隐藏层宽度
    steps: int = 12000  # 训练步数
    batch: int = 32  # 批大小
    lr: float = 3e-4  # 最大学习率
    weight_decay: float = 1e-4  # 权重衰减
    warmup: int = 500  # 学习率线性升温步数，之后余弦衰减到 0
    grad_clip: float = 1.0  # 梯度裁剪范数上限
    recon_weight: float = 1.0  # 自编码器像素重建损失权重
    latent_weight: float = 1.0  # 隐空间多步预测损失权重
    pixel_weight: float = 1.0  # 预测隐状态解码回像素的损失权重
    readout_weight: float = 1.0  # 任务进度与标签判定头损失权重
    high_progress_prob: float = 0.15  # 每批中从高进度片段采样的比例，缓解成功帧稀少
    log_every: int = 100  # 每隔多少步记录一次训练指标
    eval_every: int = 1000  # 每隔多少步评估验证集并保存续训检查点
    val_batches: int = 20  # 每次验证评估的批次数
    snapshots: list[int] = field(default_factory=list)  # 在这些步数另存并登记快照（供消融实验用）
    latent_noise_std: float = 0.0  # 训练时向隐空间历史窗口注入的高斯噪声标准差，增强抗漂移能力（v0.4）
    use_success_head: bool = False  # 判定头是否额外训练独立的二分类成功头（v0.4）
    diffusion_steps: int = 20  # 仅对 diffusion 世界模型后端有效：训练加噪步数（FR-W5）
    sample_steps: int = 4  # 仅对 diffusion 世界模型后端有效：DDIM 少步采样步数（FR-W5）
    # v0.5 长视野与抗漂移训练配置（默认保持与 v0.3/v0.4 检查点兼容）
    two_stage: bool = False  # 先训练表征与判定头，再冻结表征专训长视野动力学
    stage1_steps: int = 0  # 两阶段训练时阶段一的步数；0 表示按总步数的 40% 自动划分
    rollout_schedule: list[int] = field(default_factory=list)  # 长视野课程展开步数列表，如 [4, 8, 12]
    scheduled_sampling_max: float = 0.0  # 动力学训练窗口中以自回归预测替换真值的最大概率（0–1）
    dynamics_readout_weight: float = 0.0  # 允许判定头损失反传至动力学预测隐状态 z_pred 的权重（>0 解除截断）
    latent_bound: float = 0.0  # 动力学预测隐状态的对称软限幅上界（如 4.0）；0 表示不限幅
    ema: float = 0.0  # 世界模型权重指数滑动平均衰减率（如 0.995）；0 表示关闭
    diffusion_init: str = "zeros"  # diffusion 推理起噪方式：zeros（v0.4 兼容）| fixed_noise | flow
    appearance_dim: int = 128  # hybrid 后端：首帧静态外观隐向量维度
    state_hidden: int = 256  # hybrid 后端：低维状态动力学网络宽度
    state_layers: int = 4  # hybrid 后端：低维状态动力学网络层数
    pseudo_label_unlabeled: bool = True  # hybrid 阶段二是否用冻结视觉状态编码器为无标签训练回合打伪标签


@dataclass
class EvalConfig:
    suite: str = "main"  # 评测集的名称
    n_inits: int = 50  # 评测集里初始状态的个数（只在生成评测集时用）
    max_steps: int = 0  # 每回合步数上限；0 表示用任务自己的上限
    n_exec: int = 1  # 每次调用策略后，执行动作分块里的前几个动作
    batch: int = 16  # 并行评测的回合数
    seed: int = 0  # 评测时策略的随机种子


@dataclass
class LLMModelConfig:
    """一个语言模型的接入方式。密钥不写在这里：api_key_env 是存放密钥的环境变量的名字。"""

    # openai：OpenAI 兼容的 HTTP 接口，提示的渲染与输出的解析由服务端做；
    # ollama：Ollama 的原样补全，渲染与解析由项目自己做（各模型看到的工具描述逐字相同）
    backend: str = "openai"
    base_url: str = "http://127.0.0.1:11434/v1"  # openai 后端带 /v1；ollama 后端是服务的根地址
    model: str = ""  # 推理服务里的模型标识
    assistant_prefix: str = ""  # 只对 ollama 后端有效：接在助手开头之后的文字；带思考的模型写 "<think>\n"
    num_ctx: int = (
        0  # 只对 ollama 后端有效：上下文长度（token）；0 表示用服务的默认值。超出时服务端会截掉提示的开头
    )
    api_key_env: str = ""  # 密钥所在的环境变量名；本机服务不需要
    price_in: float = 0.0  # 每百万输入 token 的价格
    price_out: float = 0.0  # 每百万输出 token 的价格


OLLAMA_URL = "http://127.0.0.1:11434"  # 本机 Ollama 服务的根地址


def _default_llm_models() -> dict[str, LLMModelConfig]:
    return {
        "qwen7b": LLMModelConfig(backend="ollama", base_url=OLLAMA_URL, model="qwen2.5:7b", num_ctx=8192),
        "qwen08b": LLMModelConfig(
            backend="ollama",
            base_url=OLLAMA_URL,
            model="qwen3.5:0.8b",
            assistant_prefix="<think>\n",
            num_ctx=8192,
        ),
    }


@dataclass
class LLMConfig:
    """模型网关。models 是「名称 → 接入方式」，其余各处只用名称指代模型。"""

    default: str = "qwen7b"  # chat 与 aieval 不指定模型时用它
    fallback: str = ""  # 重试后仍失败时改用它；空表示不降级
    timeout_s: float = 120.0  # 单次请求的超时
    retries: int = 2  # 超时或服务端报错时再试几次
    cache: bool = True  # 相同的请求直接取上次的回答；测延迟时关掉
    models: dict[str, LLMModelConfig] = field(default_factory=_default_llm_models)


@dataclass
class AgentConfig:
    """Agent 的循环：各项上限、上下文预算、结果校验的开关。一轮对话超出任何一项上限就停下并如实说明。"""

    max_steps: int = 8  # 一轮对话里最多调用几次模型
    max_tool_calls: int = 12  # 一轮对话里最多执行几次工具调用
    max_tokens: int = 60000  # 一轮对话里输入与输出 token 的总量上限
    max_seconds: float = 300.0  # 一轮对话的时间上限（秒）；到点后不再发起新的模型调用
    answer_tokens: int = 768  # 每次模型调用的输出上限
    context_tokens: int = (
        6000  # 上下文预算：上一次请求的输入超过它时，较早的工具输出换成一行摘要。应小于模型的上下文长度
    )
    observation_chars: int = 4000  # 单次工具输出给模型看的字符数上限；超出的部分省略（原文仍留在对话记录里）
    verify: bool = True  # 结果校验：回答里的数字找不到出处时让模型重答一次。关掉用来测量它的作用


@dataclass
class TuneConfig:
    """领域小模型（A3）：微调语料、LoRA 训练、合并量化与导出部署。"""

    corpus: str = "toolcall"  # 语料名称，存放在 workspace/corpora/<名称>/
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"  # 基座模型的 Hugging Face 标识或本地目录
    teacher: str = "qwen7b"  # 改写指令用的教师模型（[llm.models] 里的名称）；空表示不做改写
    per_template: int = 8  # 每条训练模板抽取的槽位组合数
    paraphrases: int = 2  # 每条种子指令由教师模型改写的条数；0 表示不改写
    val_frac: float = 0.1  # 语料验证集占比（按组切分）
    fewshot_k: int = 6  # C3 少样本提示的示例条数（从语料训练部分确定性抽取）
    lora_r: int = 16  # LoRA 秩
    lora_alpha: int = 32  # LoRA 缩放系数
    lora_dropout: float = 0.05  # LoRA dropout
    max_seq_len: int = 2048  # 单条样本 token 上限
    steps: int = 240  # 优化器更新步数
    batch: int = 1  # 单次前向的样本数
    grad_accum: int = 8  # 梯度累积步数（有效批大小 = batch × grad_accum）
    lr: float = 2e-4  # 最大学习率
    weight_decay: float = 0.01  # 权重衰减
    warmup: int = 24  # 学习率线性升温步数
    log_every: int = 10  # 每隔多少步记录一次训练损失
    eval_every: int = 40  # 每隔多少步在验证集上算一次损失
    val_samples: int = 32  # 每次验证评估的样本数
    export_name: str = "roboarena-1.5b"  # 导入本机推理服务时的模型名称前缀
    quantize: str = "q4_K_M"  # 量化档位（如 q4_K_M）


@dataclass
class ServeConfig:
    """在线服务（M5a）：监听地址、鉴权、限流与遥操作并发上限。"""

    host: str = "127.0.0.1"  # 监听地址；监听非回环地址而 auth="off" 时服务拒绝启动
    port: int = 8000  # 监听端口
    auth: str = "off"  # off 仅限本机回环免令牌，on 强制 API 令牌鉴权
    jobs_rate_limit: int = 20  # 滑动窗口内单个调用方最多提交几次任务
    jobs_rate_window_s: float = 60.0  # 提交任务的限流窗口（秒）
    max_teleop_sessions: int = 2  # 同时在线的遥操作会话数上限


@dataclass
class Config:
    seed: int = 0
    workspace: WorkspaceConfig = field(default_factory=WorkspaceConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    data: DataConfig = field(default_factory=DataConfig)
    rollouts: RolloutConfig = field(default_factory=RolloutConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    diffusion: PolicyConfig = field(default_factory=lambda: PolicyConfig(ema=0.999))
    zoo: ZooConfig = field(default_factory=ZooConfig)
    worldmodel: WorldModelConfig = field(default_factory=WorldModelConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    tune: TuneConfig = field(default_factory=TuneConfig)
    serve: ServeConfig = field(default_factory=ServeConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_toml(self) -> str:
        return dump_toml(self.to_dict())

    def digest(self) -> str:
        return sha256_text(canonical_json(self.to_dict()))


LLM_BACKENDS = ("openai", "ollama")
SERVE_AUTH_MODES = ("off", "on")
WM_BACKENDS = ("latent", "diffusion", "hybrid")
DIFFUSION_INIT_MODES = ("zeros", "fixed_noise", "flow")
_NAME = re.compile(r"[A-Za-z0-9_-]+")


def _coerce(value: Any, expected: Any, key: str) -> Any:
    if get_origin(expected) is list:
        if not isinstance(value, list):
            raise ConfigError(f"配置项 {key} 应为列表，实际是 {type(value).__name__}：{value!r}")
        (item_type,) = get_args(expected)
        return [_coerce(v, item_type, f"{key}[{i}]") for i, v in enumerate(value)]
    if expected is float and type(value) is int:
        return float(value)
    if type(value) is not expected:
        raise ConfigError(f"配置项 {key} 应为 {expected.__name__}，实际是 {type(value).__name__}：{value!r}")
    return value


def _apply(obj: Any, data: Mapping[str, Any], prefix: str = "") -> None:
    hints = get_type_hints(type(obj))
    for key, value in data.items():
        if key not in hints:
            raise ConfigError(f"未知的配置项：{prefix}{key}")
        current = getattr(obj, key)
        if is_dataclass(current):
            if not isinstance(value, Mapping):
                raise ConfigError(f"配置项 {prefix}{key} 应为一个表")
            _apply(current, value, f"{prefix}{key}.")
        elif get_origin(hints[key]) is dict:
            _apply_named(current, value, get_args(hints[key])[1], prefix + key)
        else:
            setattr(obj, key, _coerce(value, hints[key], prefix + key))


def _apply_named(table: dict[str, Any], data: Any, item_type: type, key: str) -> None:
    """「名称 → 表」的配置项：已有的名称只改提到的字段，新名称先按默认值建一项。"""
    if not isinstance(data, Mapping):
        raise ConfigError(f"配置项 {key} 应为一个表")
    for name, value in data.items():
        if not _NAME.fullmatch(name):
            raise ConfigError(f"配置项 {key} 里的名称 {name} 只能由字母、数字、下划线、连字符组成")
        if not isinstance(value, Mapping):
            raise ConfigError(f"配置项 {key}.{name} 应为一个表")
        entry = table.get(name) or item_type()
        _apply(entry, value, f"{key}.{name}.")
        table[name] = entry


def _validate(cfg: Config) -> None:
    """单个配置项的类型没问题之后，再查各项之间是否自洽。"""
    for key, value in asdict(cfg.agent).items():
        if not isinstance(value, bool) and value <= 0:
            raise ConfigError(f"配置项 agent.{key} 应大于 0：{value}")
    tune = cfg.tune
    for key in ("per_template", "lora_r", "lora_alpha", "max_seq_len", "steps", "batch", "grad_accum"):
        if getattr(tune, key) <= 0:
            raise ConfigError(f"配置项 tune.{key} 应大于 0：{getattr(tune, key)}")
    if tune.paraphrases < 0 or tune.fewshot_k < 0 or tune.warmup < 0:
        raise ConfigError("配置项 tune.paraphrases / fewshot_k / warmup 不能是负数")
    if not 0.0 <= tune.val_frac < 1.0:
        raise ConfigError(f"配置项 tune.val_frac 应在 [0, 1) 内：{tune.val_frac}")
    llm = cfg.llm
    for key, name in (("default", llm.default), ("fallback", llm.fallback)):
        if name and name not in llm.models:
            known = "、".join(llm.models) or "（空）"
            raise ConfigError(
                f"配置项 llm.{key} 指的模型 {name} 没有在 llm.models 里定义；已定义的有：{known}"
            )
    if not llm.default:
        raise ConfigError("配置项 llm.default 不能为空")
    if llm.retries < 0:
        raise ConfigError(f"配置项 llm.retries 不能是负数：{llm.retries}")
    if llm.timeout_s <= 0:
        raise ConfigError(f"配置项 llm.timeout_s 应大于 0：{llm.timeout_s}")
    for name, model in llm.models.items():
        if model.num_ctx < 0:
            raise ConfigError(f"配置项 llm.models.{name}.num_ctx 不能是负数：{model.num_ctx}")
        if model.backend not in LLM_BACKENDS:
            raise ConfigError(
                f"配置项 llm.models.{name}.backend 应为 {'、'.join(LLM_BACKENDS)} 之一，实际是 {model.backend!r}"
            )
    serve = cfg.serve
    if serve.auth not in SERVE_AUTH_MODES:
        raise ConfigError(f"配置项 serve.auth 应为 {'、'.join(SERVE_AUTH_MODES)} 之一，实际是 {serve.auth!r}")
    if not 1 <= serve.port <= 65535:
        raise ConfigError(f"配置项 serve.port 应在 1 到 65535 之间：{serve.port}")
    if serve.jobs_rate_limit <= 0:
        raise ConfigError(f"配置项 serve.jobs_rate_limit 应大于 0：{serve.jobs_rate_limit}")
    if serve.jobs_rate_window_s <= 0:
        raise ConfigError(f"配置项 serve.jobs_rate_window_s 应大于 0：{serve.jobs_rate_window_s}")
    if serve.max_teleop_sessions <= 0:
        raise ConfigError(f"配置项 serve.max_teleop_sessions 应大于 0：{serve.max_teleop_sessions}")
    wm = cfg.worldmodel
    if wm.backend not in WM_BACKENDS:
        raise ConfigError(
            f"配置项 worldmodel.backend 应为 {'、'.join(WM_BACKENDS)} 之一，实际是 {wm.backend!r}"
        )
    for key in (
        "context_frames",
        "rollout_steps",
        "latent_channels",
        "ae_width",
        "d_model",
        "n_heads",
        "n_layers",
        "readout_hidden",
        "steps",
        "batch",
        "log_every",
        "eval_every",
        "val_batches",
    ):
        if getattr(wm, key) <= 0:
            raise ConfigError(f"配置项 worldmodel.{key} 应大于 0：{getattr(wm, key)}")
    if wm.d_model % wm.n_heads != 0:
        raise ConfigError(f"配置项 worldmodel.d_model（{wm.d_model}）必须能被 n_heads（{wm.n_heads}）整除")
    if wm.lr <= 0 or wm.grad_clip <= 0:
        raise ConfigError("配置项 worldmodel.lr 与 grad_clip 应大于 0")
    if wm.warmup < 0 or wm.weight_decay < 0:
        raise ConfigError("配置项 worldmodel.warmup 与 weight_decay 不能是负数")
    if not 0.0 <= wm.high_progress_prob <= 1.0:
        raise ConfigError(f"配置项 worldmodel.high_progress_prob 应在 [0, 1] 内：{wm.high_progress_prob}")
    if wm.latent_noise_std < 0.0:
        raise ConfigError(f"配置项 worldmodel.latent_noise_std 不能是负数：{wm.latent_noise_std}")
    if wm.diffusion_steps <= 0 or wm.sample_steps <= 0 or wm.sample_steps > wm.diffusion_steps:
        raise ConfigError(
            f"配置项 worldmodel.sample_steps（{wm.sample_steps}）应在 1 到 diffusion_steps（{wm.diffusion_steps}）之间"
        )
    if wm.stage1_steps < 0:
        raise ConfigError(f"配置项 worldmodel.stage1_steps 不能是负数：{wm.stage1_steps}")
    if any(h <= 0 for h in wm.rollout_schedule):
        raise ConfigError(f"配置项 worldmodel.rollout_schedule 中的步数必须都大于 0：{wm.rollout_schedule}")
    if not 0.0 <= wm.scheduled_sampling_max <= 1.0:
        raise ConfigError(
            f"配置项 worldmodel.scheduled_sampling_max 应在 [0, 1] 内：{wm.scheduled_sampling_max}"
        )
    if wm.dynamics_readout_weight < 0.0:
        raise ConfigError(
            f"配置项 worldmodel.dynamics_readout_weight 不能是负数：{wm.dynamics_readout_weight}"
        )
    if wm.latent_bound < 0.0:
        raise ConfigError(f"配置项 worldmodel.latent_bound 不能是负数：{wm.latent_bound}")
    if not 0.0 <= wm.ema < 1.0:
        raise ConfigError(f"配置项 worldmodel.ema 应在 [0, 1) 内：{wm.ema}")
    if wm.diffusion_init not in DIFFUSION_INIT_MODES:
        raise ConfigError(
            f"配置项 worldmodel.diffusion_init 应为 {'、'.join(DIFFUSION_INIT_MODES)} 之一，实际是 {wm.diffusion_init!r}"
        )
    for key in ("appearance_dim", "state_hidden", "state_layers"):
        if getattr(wm, key) <= 0:
            raise ConfigError(f"配置项 worldmodel.{key} 应大于 0：{getattr(wm, key)}")


def split_override(item: str) -> tuple[str, Any]:
    """把 "eval.max_steps=50" 拆成（键，值）。值按 TOML 解析，解析不了当作字符串。"""
    if "=" not in item:
        raise ConfigError(f"覆盖项应写成 键=值：{item!r}")
    key, raw = item.split("=", 1)
    try:
        value = tomllib.loads(f"v = {raw}")["v"]
    except tomllib.TOMLDecodeError:
        value = raw.strip()
    return key.strip(), value


def _parse_override(item: str) -> dict[str, Any]:
    """把 "eval.max_steps=50" 变成 {"eval": {"max_steps": 50}}。值按 TOML 解析，解析不了当作字符串。"""
    key, value = split_override(item)
    nested: dict[str, Any] = {}
    cursor = nested
    parts = key.split(".")
    for part in parts[:-1]:
        cursor = cursor.setdefault(part, {})
    cursor[parts[-1]] = value
    return nested


def config_dir() -> Path:
    """预设配置所在的目录：环境变量 → 当前目录下的 configs → 仓库里的 configs。"""
    if env := os.environ.get("ROBOARENA_CONFIG_DIR"):
        return Path(env)
    local = Path.cwd() / "configs"
    return local if local.is_dir() else Path(__file__).resolve().parents[2] / "configs"


def load_config(path: str | Path | None = None, overrides: Sequence[str] = ()) -> Config:
    """读取配置。没有指定文件且处于冒烟模式（ROBOARENA_QUICK=1）时，用 configs/quick.toml。"""
    if path is None and is_quick():
        path = config_dir() / "quick.toml"
    cfg = Config()
    if path is not None:
        path = Path(path)
        if not path.is_file():
            raise ConfigError(f"找不到配置文件：{path}")
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as e:
            raise ConfigError(f"配置文件 {path} 不是合法的 TOML：{e}") from e
        _apply(cfg, data)
    for item in overrides:
        _apply(cfg, _parse_override(item))
    _validate(cfg)
    return cfg


def with_overrides(cfg: Config, overrides: Sequence[str]) -> Config:
    """在 cfg 的副本上应用覆盖项并校验，原来的 cfg 不变。未知的键、类型不对都会报错。"""
    changed = copy.deepcopy(cfg)
    for item in overrides:
        _apply(changed, _parse_override(item))
    _validate(changed)
    return changed


def _field_docs(cls: type) -> dict[str, str]:
    """字段的说明：取源码里字段定义后面的行内注释。"""
    names = set(get_type_hints(cls))
    docs: dict[str, str] = {}
    current: str | None = None
    for line in inspect.getsource(cls).splitlines():
        if (m := re.match(r"\s+(\w+)\s*:", line)) and m.group(1) in names:
            current = m.group(1)
        if current is not None and current not in docs and "#" in line:
            docs[current] = line.split("#", 1)[1].strip()
    return docs


def describe_config(section: str = "") -> list[dict[str, Any]]:
    """配置项的清单：键、类型、默认值、说明。section 给出时只列这一段（如 "policy"）。"""
    found: list[dict[str, Any]] = []

    def walk(obj: Any, prefix: str) -> None:
        docs = _field_docs(type(obj))
        for name, hint in get_type_hints(type(obj)).items():
            value = getattr(obj, name)
            if is_dataclass(value):
                walk(value, f"{prefix}{name}.")
            elif not isinstance(value, dict):  # 「名称 → 表」的项不在这里展开
                kind = hint.__name__ if isinstance(hint, type) else str(hint)
                found.append(
                    {"key": prefix + name, "type": kind, "default": value, "doc": docs.get(name, "")}
                )

    walk(Config(), "")
    if not section:
        return found
    chosen = [f for f in found if f["key"] == section or f["key"].startswith(section + ".")]
    if not chosen:
        sections = "、".join(n for n, v in vars(Config()).items() if is_dataclass(v))
        raise ConfigError(f"没有名为 {section} 的配置段；有的是：{sections}")
    return chosen


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, str):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return '"' + escaped.replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r") + '"'
    if isinstance(value, list | tuple):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    raise ConfigError(f"无法写成 TOML 的值：{value!r}")


def dump_toml(data: Mapping[str, Any], prefix: str = "") -> str:
    """把嵌套字典写成 TOML（标准库只有读，没有写）。只支持配置里用到的类型。"""
    lines = [f"{k} = {_toml_value(v)}" for k, v in data.items() if not isinstance(v, Mapping)]
    blocks = ["\n".join(lines)] if lines else []
    for key, value in data.items():
        if isinstance(value, Mapping):
            name = f"{prefix}{key}"
            body = dump_toml(value, f"{name}.")
            blocks.append(f"[{name}]\n{body}".rstrip())
    return "\n\n".join(blocks) + "\n"
