"""单回合真实 vs 神经并排回放（FR-U5，v0.4）。

复用共享的 `evaluate(..., trace=...)` 循环，在指定评测集的同一初始状态上分别用真实仿真器与神经仿真器
闭环展开一个回合，返回对齐后的逐帧画面与进度序列，供前端弹窗逐帧滑动对比。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from roboarena.config import Config
from roboarena.core.errors import RoboArenaError
from roboarena.core.seeding import make_rng
from roboarena.eval.runner import evaluate
from roboarena.policies import build_policy
from roboarena.sim import REAL, NeuralSim, build_simulator
from roboarena.store.registry import checkpoint_path, get_artifact
from roboarena.store.suites import load_suite
from roboarena.store.workspace import Workspace
from roboarena.tasks import get_task
from roboarena.tasks.api import StepResult


@dataclass(frozen=True)
class EpisodeReplay:
    task: str
    suite: str
    policy: str
    worldmodel: str
    init_index: int
    max_steps: int
    real_success: bool
    real_steps: int
    real_max_progress: float
    real_frames: list[np.ndarray]
    real_progress: list[float]
    neural_success: bool | None
    neural_steps: int | None
    neural_max_progress: float | None
    neural_frames: list[np.ndarray] | None
    neural_progress: list[float] | None
    neural_drift: list[float] | None = None


def _extract_trace(trace: list[tuple[np.ndarray | None, StepResult]]) -> tuple[list[np.ndarray], list[float]]:
    frames = [step_res.frames[0].copy() for _, step_res in trace]
    progress = [round(float(step_res.progress[0]), 4) for _, step_res in trace]
    return frames, progress


def _pad_to(
    frames: list[np.ndarray],
    progress: list[float],
    target_len: int,
    drift: list[float] | None = None,
) -> None:
    if not frames:
        return
    while len(frames) < target_len:
        frames.append(frames[-1])
        progress.append(progress[-1])
        if drift is not None and drift:
            drift.append(drift[-1])


def replay_episode(
    ws: Workspace,
    cfg: Config,
    policy_name: str,
    worldmodel_name: str = REAL,
    *,
    init_index: int = 0,
    max_steps: int = 40,
    n_exec: int | None = None,
    seed: int | None = None,
) -> EpisodeReplay:
    """在指定初始状态上运行真实仿真器（以及可选的神经仿真器），返回同步帧序列。"""
    task = get_task(cfg.task.name)
    spec = task.spec
    suite = load_suite(ws, spec.name, cfg.eval.suite)
    if not 0 <= init_index < len(suite.inits):
        raise RoboArenaError(f"初始状态下标 {init_index} 超出范围（0 到 {len(suite.inits) - 1}）")
    init = task.decode_init(suite.inits[init_index])

    pol_art = get_artifact(ws, policy_name, kind="policy")
    if pol_art.task != spec.name:
        raise RoboArenaError(f"策略 {policy_name} 属于任务 {pol_art.task}，当前任务是 {spec.name}")
    policy = build_policy(pol_art.backend, spec, pol_art.params, checkpoint_path(ws, pol_art), pol_art.name)

    steps_limit = min(max_steps, cfg.eval.max_steps or spec.max_steps)
    exec_n = min(n_exec if n_exec is not None else cfg.eval.n_exec, policy.chunk)
    eval_seed = cfg.seed if seed is None else seed

    real_trace: list[tuple[np.ndarray | None, StepResult]] = []
    real_sim = build_simulator(ws, task, REAL)
    try:
        real_res = evaluate(
            policy,
            real_sim,
            [init],
            max_steps=steps_limit,
            n_exec=exec_n,
            rng=make_rng(eval_seed, f"replay:{policy_name}:{init_index}"),
            trace=real_trace,
        )[0]
    finally:
        real_sim.close()
    real_frames, real_progress = _extract_trace(real_trace)

    neural_success: bool | None = None
    neural_steps: int | None = None
    neural_max_progress: float | None = None
    neural_frames: list[np.ndarray] | None = None
    neural_progress: list[float] | None = None
    neural_drift: list[float] | None = None

    if worldmodel_name != REAL:
        neural_trace: list[tuple[np.ndarray | None, StepResult]] = []
        drifts: list[float] = []
        neural_sim = build_simulator(ws, task, worldmodel_name, track_drift=True)

        class _DriftTap:
            name = neural_sim.name

            def reset(self, inits):
                res = neural_sim.reset(inits)
                drifts.append(0.0)
                return res

            def step(self, actions):
                res = neural_sim.step(actions)
                if isinstance(neural_sim, NeuralSim) and neural_sim.last_drift is not None:
                    drifts.append(round(float(neural_sim.last_drift[0]), 5))
                else:
                    drifts.append(0.0)
                return res

            def close(self) -> None:
                neural_sim.close()

        try:
            neural_res = evaluate(
                policy,
                _DriftTap(),
                [init],
                max_steps=steps_limit,
                n_exec=exec_n,
                rng=make_rng(eval_seed, f"replay:{policy_name}:{init_index}"),
                trace=neural_trace,
            )[0]
        finally:
            neural_sim.close()
        neural_frames, neural_progress = _extract_trace(neural_trace)
        neural_drift = drifts[: len(neural_frames)]
        neural_success = neural_res.success
        neural_steps = neural_res.steps
        neural_max_progress = round(neural_res.max_progress, 4)

        # 若一边提前结束，定格最后一帧，保证前端单个进度滑块两端帧数对齐
        target_len = max(len(real_frames), len(neural_frames))
        _pad_to(real_frames, real_progress, target_len)
        _pad_to(neural_frames, neural_progress, target_len, neural_drift)

    return EpisodeReplay(
        task=spec.name,
        suite=suite.name,
        policy=policy_name,
        worldmodel=worldmodel_name,
        init_index=init_index,
        max_steps=steps_limit,
        real_success=real_res.success,
        real_steps=real_res.steps,
        real_max_progress=round(real_res.max_progress, 4),
        real_frames=real_frames,
        real_progress=real_progress,
        neural_success=neural_success,
        neural_steps=neural_steps,
        neural_max_progress=neural_max_progress,
        neural_frames=neural_frames,
        neural_progress=neural_progress,
        neural_drift=neural_drift,
    )
