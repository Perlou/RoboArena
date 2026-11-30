"""3D 桌面机械臂推块任务（armpush）的 MuJoCo 真实仿真器。

特点：
- 共享单个只读 MjModel 与单个可复用离线 mujoco.Renderer(96×96)，每个并行回合独立维护一份 MjData，
  严格保证批量并行与逐个步进逐位一致且内存占用极低；
- Linux 无头环境下自动配置 MUJOCO_GL=osmesa，macOS 使用原生 CGL 离线渲染。
"""

from __future__ import annotations

import math
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from roboarena.tasks.api import StepResult

if TYPE_CHECKING:
    from roboarena.tasks.armpush import ArmPushInit

FRAME_SIZE = 96
N_SUBSTEPS = 20  # 20 × 0.005 s = 0.1 s → 10 Hz 控制频率
BLOCK_HALF_H = 0.025
PROGRESS_SCALE = 0.40  # 物体到目标距离为 0.40 m 时进度归零
SUCCESS_THRESHOLD = 0.90  # 对应木块中心距目标圆心 < 0.04 m
ACTION_LOW = np.array([-0.24, -0.24, 0.035], dtype=np.float32)
ACTION_HIGH = np.array([0.24, 0.24, 0.16], dtype=np.float32)

_SCENE_XML = Path(__file__).with_name("scene.xml")
_MODEL_CACHE: Any = None


def _ensure_mujoco() -> Any:
    if sys.platform.startswith("linux") and "MUJOCO_GL" not in os.environ:
        os.environ["MUJOCO_GL"] = "osmesa"
    import mujoco

    return mujoco


def _load_model() -> Any:
    global _MODEL_CACHE
    mujoco = _ensure_mujoco()
    if _MODEL_CACHE is None:
        _MODEL_CACHE = mujoco.MjModel.from_xml_path(str(_SCENE_XML))
    return _MODEL_CACHE


def _quat_to_yaw(quat: np.ndarray) -> float:
    """将 MuJoCo 四元数 [w, x, y, z] 转为绕 Z 轴偏航角 (-π, π]。"""
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    return float(math.atan2(siny, cosy))


class ArmPushSim:
    """基于 MuJoCo 3.x 的 3D 机械臂推块真实仿真器（满足 Simulator 协议）。"""

    name = "real"

    def __init__(self) -> None:
        self._mujoco = _ensure_mujoco()
        self._model = _load_model()
        self._renderer: Any = None
        self._datas: list[Any] = []
        self._goals = np.zeros((0, 2), dtype=np.float32)
        self._n = 0
        self._ee_site_id = int(
            self._mujoco.mj_name2id(self._model, self._mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        )
        self._block_body_id = int(
            self._mujoco.mj_name2id(self._model, self._mujoco.mjtObj.mjOBJ_BODY, "block")
        )
        self._target_mocap_id = int(
            self._model.body_mocapid[
                self._mujoco.mj_name2id(self._model, self._mujoco.mjtObj.mjOBJ_BODY, "target")
            ]
        )

    def _ensure_renderer(self) -> Any:
        if self._renderer is None:
            self._renderer = self._mujoco.Renderer(self._model, height=FRAME_SIZE, width=FRAME_SIZE)
        return self._renderer

    def reset(self, inits: Sequence[ArmPushInit]) -> StepResult:
        mujoco = self._mujoco
        self._n = len(inits)
        while len(self._datas) < self._n:
            self._datas.append(mujoco.MjData(self._model))
        self._goals = np.zeros((self._n, 2), dtype=np.float32)

        for i, init in enumerate(inits):
            data = self._datas[i]
            mujoco.mj_resetData(self._model, data)
            ex, ey, ez = init.ee
            bx, by, yaw = init.obj
            gx, gy = init.goal
            data.qpos[0] = ex
            data.qpos[1] = ey
            data.qpos[2] = ez
            data.qpos[3] = bx
            data.qpos[4] = by
            data.qpos[5] = BLOCK_HALF_H
            data.qpos[6] = math.cos(0.5 * yaw)
            data.qpos[7] = 0.0
            data.qpos[8] = 0.0
            data.qpos[9] = math.sin(0.5 * yaw)
            data.qvel[:] = 0.0
            data.ctrl[0] = ex
            data.ctrl[1] = ey
            data.ctrl[2] = ez
            data.mocap_pos[self._target_mocap_id] = [gx, gy, 0.002]
            data.mocap_quat[self._target_mocap_id] = [1.0, 0.0, 0.0, 0.0]
            mujoco.mj_forward(self._model, data)
            self._goals[i] = (gx, gy)

        return self._observe()

    def step(self, actions: np.ndarray) -> StepResult:
        arr = np.asarray(actions, dtype=np.float32)
        if arr.shape != (self._n, 3):
            raise ValueError(f"动作的形状是 {arr.shape}，应为 [{self._n}, 3]")
        clipped = np.clip(arr, ACTION_LOW, ACTION_HIGH)
        mujoco = self._mujoco
        for i in range(self._n):
            data = self._datas[i]
            data.ctrl[0] = float(clipped[i, 0])
            data.ctrl[1] = float(clipped[i, 1])
            data.ctrl[2] = float(clipped[i, 2])
            for _ in range(N_SUBSTEPS):
                mujoco.mj_step(self._model, data)
        return self._observe()

    def _observe(self) -> StepResult:
        renderer = self._ensure_renderer()
        frames = np.empty((self._n, FRAME_SIZE, FRAME_SIZE, 3), dtype=np.uint8)
        ee_pos = np.empty((self._n, 3), dtype=np.float32)
        obj_pose = np.empty((self._n, 3), dtype=np.float32)
        progress = np.empty((self._n,), dtype=np.float32)

        for i in range(self._n):
            data = self._datas[i]
            renderer.update_scene(data, camera="main_cam")
            frames[i] = renderer.render()

            ee = data.site_xpos[self._ee_site_id]
            ee_pos[i] = (float(ee[0]), float(ee[1]), float(ee[2]))

            bpos = data.xpos[self._block_body_id]
            bquat = data.xquat[self._block_body_id]
            yaw = _quat_to_yaw(bquat)
            obj_pose[i] = (float(bpos[0]), float(bpos[1]), yaw)

            dist = float(
                math.hypot(
                    float(bpos[0]) - float(self._goals[i, 0]), float(bpos[1]) - float(self._goals[i, 1])
                )
            )
            progress[i] = float(np.clip(1.0 - dist / PROGRESS_SCALE, 0.0, 1.0))

        return StepResult(
            frames=frames,
            progress=progress,
            success=progress > SUCCESS_THRESHOLD,
            labels={
                "ee_pos": ee_pos,
                "obj_pose": obj_pose,
                "goal_pos": self._goals.copy(),
            },
        )

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self._datas = []
        self._n = 0
