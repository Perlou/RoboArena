"""延迟基准（FR-S4、NFR-2）：测量仿真步进（含神经仿真器编码/预测/解码/判定各环节）、画面编码与可选策略推理的耗时分布。"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from roboarena.config import Config
from roboarena.core.errors import RoboArenaError
from roboarena.core.seeding import derive_seed, make_rng
from roboarena.eval.stats import percentile
from roboarena.policies import build_policy
from roboarena.serve.teleop import encode_png
from roboarena.sim import REAL, NeuralSim, build_simulator
from roboarena.store.registry import checkpoint_path, get_artifact
from roboarena.store.workspace import Workspace
from roboarena.tasks import get_task


@dataclass(frozen=True)
class StageStats:
    stage: str
    mean_ms: float
    p50_ms: float
    p95_ms: float


@dataclass(frozen=True)
class BenchResult:
    task: str
    sim: str
    policy: str | None
    steps: int
    warmup: int
    control_hz: float
    stages: tuple[StageStats, ...]
    total: StageStats
    achieved_hz: float


def _summarize(stage: str, samples_ms: list[float]) -> StageStats:
    mean_ms = sum(samples_ms) / max(len(samples_ms), 1)
    return StageStats(
        stage=stage,
        mean_ms=mean_ms,
        p50_ms=percentile(samples_ms, 50),
        p95_ms=percentile(samples_ms, 95),
    )


def _sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def benchmark_latency(
    ws: Workspace,
    cfg: Config,
    *,
    sim: str = REAL,
    policy_name: str | None = None,
    steps: int = 100,
    warmup: int = 10,
) -> BenchResult:
    """跑 warmup + steps 步，分别记录各环节耗时（毫秒）。"""
    if steps <= 0:
        raise RoboArenaError(f"steps 应大于 0：{steps}")
    if warmup < 0:
        raise RoboArenaError(f"warmup 不能是负数：{warmup}")

    task = get_task(cfg.task.name)
    spec = task.spec
    inits = task.sample_inits(1, derive_seed(cfg.seed, "bench:init"))
    rng = make_rng(cfg.seed, "bench:act")

    policy = None
    if policy_name is not None:
        artifact = get_artifact(ws, policy_name, kind="policy")
        if artifact.task != spec.name:
            raise RoboArenaError(f"策略 {policy_name} 属于任务 {artifact.task}，当前任务是 {spec.name}")
        policy = build_policy(
            artifact.backend, spec, artifact.params, checkpoint_path(ws, artifact), artifact.name
        )

    simulator = build_simulator(ws, task, sim, record_timings=True)
    is_neural = isinstance(simulator, NeuralSim)
    try:
        first = simulator.reset(inits)
        frame = first.frames[0]
        obs_frames = policy.obs_frames if policy is not None else 1
        history = np.repeat(first.frames[:, None], obs_frames, axis=1)

        # 神经仿真器单独测一次单帧编码耗时（reset 时调用，不计入持续步进的 total）
        encode_latent_ms: list[float] = []
        if is_neural:
            frame_t = torch.from_numpy(first.frames).to(simulator.device).unsqueeze(1)
            with torch.inference_mode():
                for step in range(warmup + steps):
                    _sync_device(simulator.device)
                    t0 = time.perf_counter()
                    simulator.model.encode(frame_t)
                    _sync_device(simulator.device)
                    dt_e = (time.perf_counter() - t0) * 1000.0
                    if step >= warmup:
                        encode_latent_ms.append(dt_e)

        policy_ms: list[float] = []
        sim_ms: list[float] = []
        predict_ms: list[float] = []
        decode_ms: list[float] = []
        readout_ms: list[float] = []
        encode_ms: list[float] = []
        total_ms: list[float] = []

        for step in range(warmup + steps):
            t_total0 = time.perf_counter()

            if policy is not None:
                t0 = time.perf_counter()
                chunk = np.asarray(policy.act(history, rng), dtype=np.float32)
                dt_pol = (time.perf_counter() - t0) * 1000.0
                action = chunk[:, 0]
            else:
                dt_pol = 0.0
                action = rng.uniform(
                    spec.action_low, spec.action_high, size=(1, len(spec.action_low))
                ).astype(np.float32)

            t1 = time.perf_counter()
            res = simulator.step(action)
            dt_sim = (time.perf_counter() - t1) * 1000.0
            frame = res.frames[0]
            if policy is not None:
                history = np.concatenate([history[:, 1:], res.frames[:, None]], axis=1)

            t2 = time.perf_counter()
            encode_png(frame)
            dt_enc = (time.perf_counter() - t2) * 1000.0

            dt_total = (time.perf_counter() - t_total0) * 1000.0
            if step >= warmup:
                if policy is not None:
                    policy_ms.append(dt_pol)
                sim_ms.append(dt_sim)
                if is_neural:
                    predict_ms.append(simulator.last_timings_ms.get("predict", 0.0))
                    decode_ms.append(simulator.last_timings_ms.get("decode", 0.0))
                    readout_ms.append(simulator.last_timings_ms.get("read_task", 0.0))
                encode_ms.append(dt_enc)
                total_ms.append(dt_total)
    finally:
        simulator.close()

    stages: list[StageStats] = []
    if policy is not None:
        stages.append(_summarize("policy_act", policy_ms))
    if is_neural:
        stages.append(_summarize("encode", encode_latent_ms))
        stages.append(_summarize("predict", predict_ms))
        stages.append(_summarize("decode", decode_ms))
        stages.append(_summarize("read_task", readout_ms))
    stages.append(_summarize("sim_step", sim_ms))
    stages.append(_summarize("encode_png", encode_ms))
    total = _summarize("total", total_ms)
    achieved_hz = 1000.0 / total.p50_ms if total.p50_ms > 0 else 0.0
    return BenchResult(
        task=spec.name,
        sim=sim,
        policy=policy_name,
        steps=steps,
        warmup=warmup,
        control_hz=spec.control_hz,
        stages=tuple(stages),
        total=total,
        achieved_hz=achieved_hz,
    )
