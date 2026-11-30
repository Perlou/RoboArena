"""与任务无关的神经仿真器（FR-W3、FR-W4、架构 4.2 节）。

reset() 借用真实仿真器渲染首帧（确保第 0 步画面与真实环境完全一致），
编码后把首帧隐状态重复 K 次作为初始上下文；之后每一步完全由世界模型自回归推进。
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor

from roboarena.core.device import get_device
from roboarena.tasks.api import InitState, Simulator, StepResult, Task
from roboarena.worldmodel.api import WorldModel


def _sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


class NeuralSim:
    """把任意满足 WorldModel 协议的模型包装成与真实仿真器同接口的 Simulator。"""

    def __init__(
        self,
        task: Task,
        model: WorldModel,
        name: str,
        *,
        backend: str = "latent",
        device: torch.device | None = None,
        record_timings: bool = False,
        track_drift: bool = False,
        reencode_every: int = 0,
    ) -> None:
        self.name = name
        self.backend = backend
        self._task = task
        self.spec = task.spec
        self.model = model
        self.device = device or get_device()
        self.record_timings = record_timings
        self.track_drift = bool(track_drift)
        self.reencode_every = int(reencode_every)
        self._real_sim: Simulator | None = None
        self._latents: Tensor | None = None  # [B, K, *Z]
        self._actions: Tensor | None = None  # [B, K, A]
        self._n = 0
        self._step_count = 0
        self.last_timings_ms: dict[str, float] = {}
        self.last_drift: np.ndarray | None = None  # [B] float32，循环一致性漂移分（v0.5）

    def _ensure_real(self) -> Simulator:
        if self._real_sim is None:
            self._real_sim = self._task.make_real_sim()
        return self._real_sim

    def reset(self, inits: Sequence[InitState]) -> StepResult:
        """调用真实仿真器渲染第 0 帧，编码并重复 K 次作为初始上下文。"""
        first = self._ensure_real().reset(inits)
        self._n = len(inits)
        k = self.model.context_frames

        with torch.inference_mode():
            t0 = time.perf_counter()
            frame_t = torch.from_numpy(first.frames).to(self.device).unsqueeze(1)  # [B, 1, H, W, 3]
            z0 = self.model.encode(frame_t)  # [B, 1, *Z]
            if self.record_timings:
                _sync_device(self.device)
                self.last_timings_ms = {"encode": (time.perf_counter() - t0) * 1000.0}
            repeat_dims = (1, k, *(1 for _ in range(z0.ndim - 2)))
            self._latents = z0.repeat(*repeat_dims)
        self._actions = None
        self._step_count = 0
        self.last_drift = np.zeros(self._n, dtype=np.float32) if self.track_drift else None
        return first

    def step(self, actions: np.ndarray) -> StepResult:
        """在隐空间中推进异步：predict → 滚动窗口 → decode + read_task。"""
        if self._latents is None:
            raise RuntimeError("请先调用 reset() 再调用 step()")
        arr = np.asarray(actions, dtype=np.float32)
        expected = (self._n, self.spec.action_dim)
        if arr.shape != expected:
            raise ValueError(f"动作的形状是 {arr.shape}，应为 [{expected[0]}, {expected[1]}]")
        clipped = np.clip(arr, self.spec.action_low, self.spec.action_high)
        a_t = torch.from_numpy(clipped).to(self.device)  # [B, A]
        k = self.model.context_frames

        if self._actions is None:
            # 与 FrameStore.worldmodel_batch 在 t=0 的前缀补齐完全一致：[a_0]*K
            self._actions = a_t.unsqueeze(1).repeat(1, k, 1)
        else:
            self._actions = torch.cat([self._actions[:, 1:], a_t.unsqueeze(1)], dim=1)

        with torch.inference_mode():
            if self.record_timings:
                _sync_device(self.device)
                t0 = time.perf_counter()
                next_z = self.model.predict(self._latents, self._actions)
                _sync_device(self.device)
                t1 = time.perf_counter()
                frames_t = self.model.decode(next_z)
                _sync_device(self.device)
                t2 = time.perf_counter()
                read = self.model.read_task(next_z)
                _sync_device(self.device)
                t3 = time.perf_counter()
                self.last_timings_ms = {
                    "predict": (t1 - t0) * 1000.0,
                    "decode": (t2 - t1) * 1000.0,
                    "read_task": (t3 - t2) * 1000.0,
                }
            else:
                next_z = self.model.predict(self._latents, self._actions)
                frames_t = self.model.decode(next_z)
                read = self.model.read_task(next_z)

            self._step_count += 1
            need_reencode = self.track_drift or (
                self.reencode_every > 0 and self._step_count % self.reencode_every == 0
            )
            z_next_window = next_z
            if need_reencode:
                re_z = self.model.encode(frames_t.unsqueeze(1))[:, 0]  # [B, *Z]
                if self.track_drift:
                    reduce_dims = tuple(range(1, next_z.ndim))
                    drift = torch.sqrt(torch.mean((next_z - re_z) ** 2, dim=reduce_dims))
                    self.last_drift = drift.cpu().numpy().astype(np.float32)
                if self.reencode_every > 0 and self._step_count % self.reencode_every == 0:
                    z_next_window = re_z

            self._latents = torch.cat([self._latents[:, 1:], z_next_window.unsqueeze(1)], dim=1)
            frames = frames_t.cpu().numpy().astype(np.uint8)
            progress = read["progress"].clamp(0.0, 1.0).cpu().numpy().astype(np.float32)
            if "success_prob" in read:
                success = read["success_prob"].cpu().numpy().astype(np.float32) > 0.5
            else:
                success = progress > self.spec.success_threshold
            labels = {field: read[field].cpu().numpy().astype(np.float32) for field in self.spec.label_fields}

        return StepResult(frames=frames, progress=progress, success=success, labels=labels)

    def close(self) -> None:
        if self._real_sim is not None:
            self._real_sim.close()
            self._real_sim = None
        self._latents = None
        self._actions = None
