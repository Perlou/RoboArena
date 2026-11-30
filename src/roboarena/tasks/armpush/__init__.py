"""3D 桌面机械臂推块任务（armpush，v0.5）：用 3-DOF 龙门机械臂将 6-DOF 刚体木块推入桌面随机目标区。

画面    96×96 RGB（MuJoCo 斜俯视透视阴影渲染）
动作    机械臂末端 3D 目标位置 [x, y, z]（米），x,y ∈ [-0.24, 0.24]，z ∈ [0.035, 0.16]
频率    10 赫兹，回合上限 150 步
进度    clip(1 - ||obj_xy - goal_xy|| / 0.40, 0, 1)
成功    progress > 0.90（木块中心距目标圆心 < 4 cm）
标签    ee_pos [3]（末端 3D 坐标）、obj_pose [3]（木块 x, y, yaw 周期角）、goal_pos [2]（目标 x, y）
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from roboarena.tasks.api import Episode, Simulator, Task, TaskSpec
from roboarena.tasks.armpush.sim import (
    ACTION_HIGH,
    ACTION_LOW,
    FRAME_SIZE,
    SUCCESS_THRESHOLD,
)


@dataclass(frozen=True)
class ArmPushInit:
    """精确确定一个 3D 机械臂推块回合的初始状态。"""

    ee: tuple[float, float, float]
    obj: tuple[float, float, float]  # (x, y, yaw)
    goal: tuple[float, float]


class ArmPushTask:
    spec = TaskSpec(
        name="armpush",
        frame_shape=(FRAME_SIZE, FRAME_SIZE, 3),
        action_low=ACTION_LOW.copy(),
        action_high=ACTION_HIGH.copy(),
        control_hz=10.0,
        max_steps=150,
        label_fields={"ee_pos": 3, "obj_pose": 3, "goal_pos": 2},
        success_threshold=SUCCESS_THRESHOLD,
        angle_fields={"obj_pose": (2,)},
    )

    def sample_inits(self, n: int, seed: int) -> list[ArmPushInit]:
        """在工作空间安全范围内采样 3D 初始状态：木块距目标 >= 0.14 m，留足后方推入空间。"""
        rng = np.random.default_rng(seed)
        inits: list[ArmPushInit] = []
        while len(inits) < n:
            bx, by = float(rng.uniform(-0.13, 0.13)), float(rng.uniform(-0.13, 0.13))
            gx, gy = float(rng.uniform(-0.17, 0.17)), float(rng.uniform(-0.17, 0.17))
            if math.hypot(bx - gx, by - gy) < 0.14:
                continue
            ex = float(rng.uniform(-0.18, 0.18))
            ey = float(rng.uniform(-0.18, 0.18))
            ez = float(rng.uniform(0.11, 0.15))
            yaw = float(rng.uniform(-math.pi, math.pi))
            inits.append(ArmPushInit(ee=(ex, ey, ez), obj=(bx, by, yaw), goal=(gx, gy)))
        return inits

    def make_real_sim(self) -> Simulator:
        from roboarena.tasks.armpush.sim import ArmPushSim

        return ArmPushSim()

    def encode_init(self, init: ArmPushInit) -> dict[str, Any]:
        return {"ee": list(init.ee), "obj": list(init.obj), "goal": list(init.goal)}

    def decode_init(self, data: dict[str, Any]) -> ArmPushInit:
        ex, ey, ez = (float(v) for v in data["ee"])
        bx, by, yaw = (float(v) for v in data["obj"])
        gx, gy = (float(v) for v in data["goal"])
        return ArmPushInit(ee=(ex, ey, ez), obj=(bx, by, yaw), goal=(gx, gy))

    def demos(self, cache_dir: Path, limit: int | None = None) -> list[Episode]:
        from roboarena.tasks.armpush.demos import generate_demos

        return generate_demos(self, limit=limit)


def make_task() -> Task:
    return ArmPushTask()
