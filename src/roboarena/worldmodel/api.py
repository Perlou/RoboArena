"""世界模型接口（docs/ARCHITECTURE.md 4.3 节）。

张量形状约定：
- B：批大小（并行回合数）
- T：序列长度
- K：上下文帧数（context_frames）
- A：动作维度（环境坐标，由模型内部归一化）
- H × W：画面尺寸（uint8，0–255）
- *Z：后端自定的隐状态形状（NeuralSim 不关心其内部结构，只维护长度为 K 的滚动窗口）
"""

from __future__ import annotations

from typing import Protocol

from torch import Tensor


class WorldModel(Protocol):
    context_frames: int

    def encode(self, frames: Tensor) -> Tensor:
        """[B, T, H, W, 3] uint8 → [B, T, *Z] float32。"""
        ...

    def predict(self, latents: Tensor, actions: Tensor) -> Tensor:
        """[B, K, *Z], [B, K, A]（环境坐标）→ 下一步隐状态 [B, *Z] float32。"""
        ...

    def decode(self, latents: Tensor) -> Tensor:
        """[B, *Z] float32 → [B, H, W, 3] uint8。"""
        ...

    def read_task(self, latents: Tensor) -> dict[str, Tensor]:
        """[B, *Z] float32 → {"progress": [B], **任务声明的各标签 [B, D]}。"""
        ...
