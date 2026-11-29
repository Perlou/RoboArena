"""训练用的帧库：把一批回合的画面、动作、进度与标签首尾相接放进内存，按下标取训练样本。

支持两种采样：
- 策略训练（policy_batch）：随机取时刻 t，返回历史画面与动作分块。
- 世界模型训练（worldmodel_batch）：在一个回合内取连续的 K + H 帧（不跨回合），
  前 K 帧为上下文（回合开头不够时用首帧补齐，与 NeuralSim.reset 对齐），后 H 帧为自回归展开目标。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from roboarena.data.episodes import load_episode
from roboarena.tasks.api import Episode


@dataclass(frozen=True)
class WorldModelBatch:
    """世界模型的一批连续序列窗口。

    actions[:, j] 是从 frames[:, j] 转移到 frames[:, j + 1] 所执行的动作（环境坐标）。
    progress 与 labels 中未标注的帧保留 NaN。
    """

    frames: np.ndarray  # [B, K + H, H_img, W_img, 3] uint8
    actions: np.ndarray  # [B, K + H - 1, A] float32
    progress: np.ndarray  # [B, K + H] float32
    success: np.ndarray  # [B, K + H] bool
    labels: dict[str, np.ndarray]  # 各 [B, K + H, D] float32


@dataclass
class FrameStore:
    frames: np.ndarray  # [N, H, W, 3] uint8，全部回合首尾相接
    actions: np.ndarray  # [N, A] float32；每个回合的最后一帧没有动作，那一格填该回合的最后一个动作
    starts: np.ndarray  # [E] 每个回合第一帧的下标
    lengths: np.ndarray  # [E] 每个回合的动作数 T（帧数是 T + 1）
    progress: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float32))  # [N] float32
    success: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=bool))  # [N] bool
    labels: dict[str, np.ndarray] = field(default_factory=dict)  # 各 [N, D] float32

    @classmethod
    def _from_sized(cls, n_frames: int, episodes: Iterable[Episode]) -> FrameStore:
        frames_arr: np.ndarray | None = None
        actions_arr: np.ndarray | None = None
        progress_arr: np.ndarray | None = None
        success_arr: np.ndarray | None = None
        labels_arr: dict[str, np.ndarray] = {}
        starts: list[int] = []
        lengths: list[int] = []
        offset = 0

        for ep in episodes:
            count = len(ep) + 1
            if frames_arr is None:
                frames_arr = np.empty((n_frames, *ep.frames.shape[1:]), dtype=np.uint8)
                actions_arr = np.empty((n_frames, *ep.actions.shape[1:]), dtype=np.float32)
                progress_arr = np.empty((n_frames,), dtype=np.float32)
                success_arr = np.empty((n_frames,), dtype=bool)
                labels_arr = {
                    k: np.empty((n_frames, *v.shape[1:]), dtype=np.float32) for k, v in ep.labels.items()
                }
            assert actions_arr is not None and progress_arr is not None and success_arr is not None
            end = offset + count
            frames_arr[offset:end] = ep.frames
            actions_arr[offset : end - 1] = ep.actions
            actions_arr[end - 1] = ep.actions[-1]
            progress_arr[offset:end] = ep.progress
            success_arr[offset:end] = ep.success
            for k, v in ep.labels.items():
                labels_arr[k][offset:end] = v
            starts.append(offset)
            lengths.append(len(ep))
            offset = end

        if frames_arr is None or actions_arr is None or progress_arr is None or success_arr is None:
            raise ValueError("没有可用的回合")
        return cls(
            frames=frames_arr[:offset],
            actions=actions_arr[:offset],
            starts=np.array(starts, dtype=np.int64),
            lengths=np.array(lengths, dtype=np.int64),
            progress=progress_arr[:offset],
            success=success_arr[:offset],
            labels={k: v[:offset] for k, v in labels_arr.items()},
        )

    @classmethod
    def from_episodes(cls, episodes: Iterable[Episode]) -> FrameStore:
        ep_list = list(episodes)
        if not ep_list:
            raise ValueError("没有可用的回合")
        total = sum(len(ep) + 1 for ep in ep_list)
        return cls._from_sized(total, ep_list)

    @classmethod
    def from_dataset_entries(cls, base_dir: Path, entries: Sequence[Mapping[str, Any]]) -> FrameStore:
        """按清单条目流式加载并预分配数组，避免拼接时内存翻倍（NFR-4）。"""
        if not entries:
            raise ValueError("没有可用的回合")
        total = sum(int(e["length"]) + 1 for e in entries)
        return cls._from_sized(total, (load_episode(base_dir / e["file"]) for e in entries))

    @property
    def n_episodes(self) -> int:
        return len(self.starts)

    @property
    def n_samples(self) -> int:
        """有动作可学的帧数：每个回合的 T 帧（最后一帧之后没有动作）。"""
        return int(self.lengths.sum())

    def policy_batch(
        self, rng: np.random.Generator, batch: int, obs_frames: int, chunk: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """随机取 batch 个时刻 t，返回 (画面 [B, obs_frames, H, W, 3]，动作 [B, chunk, A])。

        画面是 o_{t-obs_frames+1..t}，回合开头不够的用首帧补齐（评测时也是这样填历史的）。
        动作是 a_{t..t+chunk-1}，回合末尾不够的重复最后一个动作（推杆停在原地）。窗口不跨回合。
        """
        ep = rng.choice(self.n_episodes, size=batch, p=self.lengths / self.lengths.sum())
        t = rng.integers(0, self.lengths[ep])  # [B]，各回合内均匀
        start, last = self.starts[ep], self.lengths[ep] - 1
        obs_t = np.maximum(t[:, None] + np.arange(1 - obs_frames, 1)[None], 0)  # [B, obs_frames]
        act_t = np.minimum(t[:, None] + np.arange(chunk)[None], last[:, None])  # [B, chunk]
        return self.frames[start[:, None] + obs_t], self.actions[start[:, None] + act_t]

    def _high_progress_anchors(self, rollout_steps: int, threshold: float) -> tuple[np.ndarray, np.ndarray]:
        """缓存未来 H 步内包含高进度帧的 (回合下标, 锚点时刻 t) 列表。"""
        cache: dict[tuple[int, float], tuple[np.ndarray, np.ndarray]] = getattr(self, "_hp_cache", {})
        key = (rollout_steps, threshold)
        if key in cache:
            return cache[key]
        eps: list[np.ndarray] = []
        ts: list[np.ndarray] = []
        if len(self.progress) == len(self.frames):
            for idx in range(self.n_episodes):
                length = int(self.lengths[idx])
                max_t = length - rollout_steps
                if max_t < 0:
                    continue
                s = int(self.starts[idx])
                prog = self.progress[s : s + length + 1]  # [T + 1]
                # 对每个锚点 t in [0..max_t]，检查目标帧 t+1..t+H 是否存在高进度
                hi = np.isfinite(prog) & (prog >= threshold)
                if not hi.any():
                    continue
                # 前缀和加速窗口内是否存在高进度帧
                csum = np.concatenate([[0], np.cumsum(hi, dtype=np.int64)])
                counts = csum[rollout_steps + 1 : max_t + rollout_steps + 2] - csum[1 : max_t + 2]
                valid_t = np.flatnonzero(counts > 0)
                if len(valid_t):
                    eps.append(np.full(len(valid_t), idx, dtype=np.int64))
                    ts.append(valid_t.astype(np.int64))
        result = (
            np.concatenate(eps) if eps else np.empty(0, dtype=np.int64),
            np.concatenate(ts) if ts else np.empty(0, dtype=np.int64),
        )
        cache[key] = result
        self._hp_cache = cache
        return result

    def worldmodel_batch(
        self,
        rng: np.random.Generator,
        batch: int,
        context_frames: int,
        rollout_steps: int,
        *,
        high_progress_prob: float = 0.0,
        high_progress_threshold: float = 0.75,
    ) -> WorldModelBatch:
        """从回合内采样连续的 K + H 帧序列窗口（不跨回合）。

        锚点 t ∈ [0, T - H]：
        - 画面下标：clamp(t + [-K+1 .. 0], 0) 拼上 t + [1 .. H]，共 K + H 帧；
        - 动作下标：clamp(t + [-K+1 .. 0], 0) 拼上 t + [1 .. H-1]，共 K + H - 1 个动作。
        这样在 t = 0 时上下文为 [o_0]*K 与 [a_0]*K，与 NeuralSim.reset() 后的首次步进完全一致。
        """
        if context_frames < 1 or rollout_steps < 1:
            raise ValueError("context_frames 与 rollout_steps 都必须大于 0")
        valid_counts = np.maximum(self.lengths - rollout_steps + 1, 0)
        total_valid = int(valid_counts.sum())
        if total_valid <= 0:
            raise ValueError(f"没有任何回合的长度达到 rollout_steps={rollout_steps}")

        probs = valid_counts / total_valid
        n_hp = 0
        hp_ep = np.empty(0, dtype=np.int64)
        hp_t = np.empty(0, dtype=np.int64)
        if high_progress_prob > 0.0:
            cand_ep, cand_t = self._high_progress_anchors(rollout_steps, high_progress_threshold)
            if len(cand_ep) > 0:
                n_hp = min(batch, round(batch * high_progress_prob))
                picked = rng.integers(0, len(cand_ep), size=n_hp)
                hp_ep, hp_t = cand_ep[picked], cand_t[picked]

        n_uni = batch - n_hp
        uni_ep = rng.choice(self.n_episodes, size=n_uni, p=probs)
        uni_t = rng.integers(0, valid_counts[uni_ep])

        ep = np.concatenate([uni_ep, hp_ep]) if n_hp > 0 else uni_ep
        t = np.concatenate([uni_t, hp_t]) if n_hp > 0 else uni_t
        start = self.starts[ep]  # [B]

        frame_offsets = np.arange(1 - context_frames, rollout_steps + 1)[None]  # [1, K + H]
        act_offsets = np.arange(1 - context_frames, rollout_steps)[None]  # [1, K + H - 1]
        frame_idx = start[:, None] + np.maximum(t[:, None] + frame_offsets, 0)
        act_idx = start[:, None] + np.maximum(t[:, None] + act_offsets, 0)

        return WorldModelBatch(
            frames=self.frames[frame_idx],
            actions=self.actions[act_idx],
            progress=self.progress[frame_idx]
            if len(self.progress) == len(self.frames)
            else np.full((batch, context_frames + rollout_steps), np.nan, dtype=np.float32),
            success=self.success[frame_idx]
            if len(self.success) == len(self.frames)
            else np.zeros((batch, context_frames + rollout_steps), dtype=bool),
            labels={k: v[frame_idx] for k, v in self.labels.items()},
        )


def random_shift(frames: np.ndarray, max_shift: int, rng: np.random.Generator) -> np.ndarray:
    """把每个样本的画面整体平移随机的若干像素（同一样本的各帧平移量相同），露出的边用边缘像素填充。

    frames [B, K, H, W, 3]。这是像素输入的策略常用的数据增强，能明显减轻过拟合。
    """
    if max_shift <= 0:
        return frames
    b, k, h, w, _ = frames.shape
    padded = np.pad(
        frames, ((0, 0), (0, 0), (max_shift, max_shift), (max_shift, max_shift), (0, 0)), mode="edge"
    )
    dy = rng.integers(0, 2 * max_shift + 1, size=b)
    dx = rng.integers(0, 2 * max_shift + 1, size=b)
    rows = dy[:, None] + np.arange(h)[None]  # [B, H]
    cols = dx[:, None] + np.arange(w)[None]  # [B, W]
    return padded[
        np.arange(b)[:, None, None, None],
        np.arange(k)[None, :, None, None],
        rows[:, None, :, None],
        cols[:, None, None, :],
    ]
