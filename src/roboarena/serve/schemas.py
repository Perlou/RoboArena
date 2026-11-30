"""服务接口的请求与响应模型（Pydantic v2），用于自动生成 OpenAPI 文档。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

_NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:-]*$"


class LiveOut(BaseModel):
    status: Literal["ok"] = "ok"


class ReadyOut(BaseModel):
    status: Literal["ready", "not_ready"]
    version: str
    device: str
    db_ok: bool
    worker_alive: bool


class TaskOut(BaseModel):
    name: str
    frame_shape: list[int]
    action_low: list[float]
    action_high: list[float]
    control_hz: float
    max_steps: int
    label_fields: dict[str, int]


class ArtifactOut(BaseModel):
    id: int
    task: str
    name: str
    kind: Literal["policy", "worldmodel"]
    backend: str
    sha256: str
    run_id: str | None
    params: dict[str, Any]
    created_at: str


class SuiteOut(BaseModel):
    id: int
    task: str
    name: str
    fingerprint: str
    n_inits: int


class LeaderboardRowOut(BaseModel):
    rank: int
    policy: str
    n: int
    successes: int
    rate: float
    ci_low: float
    ci_high: float
    mean_max_progress: float


class LeaderboardOut(BaseModel):
    task: str
    suite: str
    sim: str
    rows: list[LeaderboardRowOut]


class PolicyPointOut(BaseModel):
    policy: str
    n_real: int
    real_rate: float
    real_ci_low: float
    real_ci_high: float
    real_max_progress: float
    n_sim: int
    sim_rate: float
    sim_ci_low: float
    sim_ci_high: float
    sim_max_progress: float


class MetricAgreementOut(BaseModel):
    spearman_rho: float | None
    ci_policy: list[float | None]
    ci_init: list[float | None]
    mmrv: float | None
    bias: float | None
    mae: float | None


class AgreementOut(BaseModel):
    task: str
    suite: str
    worldmodel: str
    n_policies: int
    max_steps: int | None
    sim_progress_threshold: float | None
    success_rate: MetricAgreementOut
    max_progress: MetricAgreementOut
    points: list[PolicyPointOut]


class OpenLoopPointOut(BaseModel):
    step: int
    mse: float
    psnr: float
    copy_init_mse: float
    copy_init_psnr: float
    copy_prev_mse: float
    progress_mae: float | None
    cycle_drift: float | None = None
    state_mae: float | None = None


class OpenLoopOut(BaseModel):
    task: str
    worldmodel: str
    dataset: str
    dataset_fp: str
    split: str
    n_episodes: int
    horizon: int
    pixel_threshold: float
    progress_threshold: float
    trusted_horizon_pixel: int
    trusted_horizon_progress: int
    trusted_horizon: int
    curve: list[OpenLoopPointOut]


class WorldModelCompareRowOut(BaseModel):
    worldmodel: str
    backend: str
    steps: int | None
    context_frames: int | None
    val_1step_mse: float | None
    val_progress_mae: float | None
    n_policies: int
    progress_rho: float | None
    progress_ci_low: float | None
    progress_ci_high: float | None
    progress_mmrv: float | None
    success_rho: float | None
    success_mmrv: float | None
    trusted_horizon: int | None


class WorldModelCompareOut(BaseModel):
    task: str
    suite: str
    max_steps: int
    rows: list[WorldModelCompareRowOut]


class EpisodeReplayOut(BaseModel):
    task: str
    suite: str
    policy: str
    worldmodel: str
    init_index: int
    max_steps: int
    real_success: bool
    real_steps: int
    real_max_progress: float
    real_frames_b64: list[str]
    real_progress: list[float]
    neural_success: bool | None
    neural_steps: int | None
    neural_max_progress: float | None
    neural_frames_b64: list[str] | None
    neural_progress: list[float] | None
    neural_drift: list[float] | None = None


class MetricPointOut(BaseModel):
    step: int
    name: str
    value: float


class RunSummaryOut(BaseModel):
    id: str
    kind: str
    status: str
    git_rev: str | None
    git_dirty: bool | None
    dataset_fp: str | None
    seed: int | None
    started_at: str
    finished_at: str | None


class RunDetailOut(RunSummaryOut):
    config: dict[str, Any]
    meta: dict[str, Any]
    metrics: list[MetricPointOut]


class EpisodeOut(BaseModel):
    init_index: int
    success: bool
    max_progress: float
    steps: int


class EvalEpisodesOut(BaseModel):
    eval_id: int
    task: str
    policy: str
    sim: str
    suite: str
    max_steps: int
    n_exec: int
    seed: int
    run_id: str | None
    status: str
    episodes: list[EpisodeOut]


class CreateEvalJobIn(BaseModel):
    kind: Literal["eval"] = "eval"
    policy: str = Field(..., pattern=_NAME_PATTERN, description="已登记策略的名称")
    sim: str = Field(default="real", pattern=_NAME_PATTERN, description="仿真器名称（real 或世界模型名）")
    suite: str | None = Field(default=None, pattern=_NAME_PATTERN, description="评测集名称；省略用当前配置")
    task: str | None = Field(default=None, pattern=_NAME_PATTERN, description="任务名称；省略用当前配置")
    max_steps: int | None = Field(default=None, ge=1, description="每回合步数上限；省略用配置或任务默认值")
    n_exec: int | None = Field(default=None, ge=1, description="每次执行动作分块的前几个动作")
    seed: int | None = Field(default=None, ge=0, description="评测随机种子")
    force: bool = Field(default=False, description="已有同键结果时是否重跑")


class JobOut(BaseModel):
    id: int
    kind: str
    payload: dict[str, Any]
    status: Literal["queued", "running", "done", "failed", "interrupted"]
    progress: float
    error: str | None
    trace_id: str | None
    token_id: int | None
    created_at: str
    updated_at: str


class ChatRequestIn(BaseModel):
    message: str = Field(..., min_length=1, max_length=8000, description="用户发给 Agent 的消息")
    session_id: str | None = Field(
        default=None,
        pattern=_NAME_PATTERN,
        description="接着某次对话（chat 运行编号）继续；省略表示开启新对话",
    )
    model: str | None = Field(
        default=None,
        pattern=_NAME_PATTERN,
        description="使用的模型名称（配置中 [llm.models] 的键）；省略用默认模型",
    )
    confirm: bool = Field(
        default=False,
        description="是否预先同意本轮中的「需确认」工具；只读令牌即使传 true 仍会被拒绝",
    )


class ToolEventOut(BaseModel):
    call_id: str
    name: str
    args: dict[str, Any]
    access: Literal["read", "write", "confirm"] | None
    status: Literal["ok", "error", "invalid", "denied", "declined", "skipped"]
    approved: bool
    observation: dict[str, Any]


class VerdictOut(BaseModel):
    ok: bool
    mentions: int
    unsupported: list[str]


class ChatTurnOut(BaseModel):
    session_id: str
    model: str
    role: Literal["read", "write"]
    answer: str
    stopped: str
    steps: int
    retried: bool
    tokens_in: int
    tokens_out: int
    latency_ms: float
    verdict: VerdictOut
    events: list[ToolEventOut]


class ChatSessionOut(BaseModel):
    session_id: str
    status: str
    model: str | None
    turns: int
    started_at: str
    finished_at: str | None
    history: list[dict[str, Any]]
