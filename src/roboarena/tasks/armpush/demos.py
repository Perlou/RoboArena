"""3D 机械臂推块任务的确定性脚本专家演示生成器（零外部下载，全标签）。

三阶段闭环状态机：
1. APPROACH_HIGH：抬高末端至安全高度 z=0.125 m，移至木块后方预备点（沿 目标→木块 方向退 0.078 m）；
2. DESCEND：到达预备点上方后垂直下降至推块接触高度 z=0.042 m；
3. PUSH：沿木块→目标方向匀速推进；若滑偏或推头跑偏则自动抬升回退重对准。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from roboarena.tasks.api import Episode
from roboarena.tasks.armpush.sim import ACTION_HIGH, ACTION_LOW, ArmPushSim

if TYPE_CHECKING:
    from roboarena.tasks.armpush import ArmPushTask

DEFAULT_DEMO_COUNT = 200
DEMO_SEED = 20261130
Z_HIGH = 0.128
Z_PUSH = 0.042
BEHIND_OFFSET = 0.078
EXTRA_LINGER = 10


def _clip_xy(xy: np.ndarray) -> np.ndarray:
    return np.clip(xy, ACTION_LOW[:2] + 0.005, ACTION_HIGH[:2] - 0.005)


def _expert_step(
    phase: int,
    ee_pos: np.ndarray,
    obj_xy: np.ndarray,
    goal_xy: np.ndarray,
    rng: np.random.Generator,
) -> tuple[int, np.ndarray]:
    """根据当前 3D 状态返回 (新阶段, 3D 动作目标 [x, y, z])。"""
    vec = goal_xy - obj_xy
    dist = float(np.linalg.norm(vec))
    dir_v = vec / max(dist, 1e-6)
    behind_xy = _clip_xy(obj_xy - BEHIND_OFFSET * dir_v)
    ee_xy = ee_pos[:2]
    ee_z = float(ee_pos[2])

    # 判断末端相对木块-目标推轴的几何关系
    to_obj = obj_xy - ee_xy
    along = float(np.dot(to_obj, dir_v))
    lateral = float(abs(to_obj[0] * dir_v[1] - to_obj[1] * dir_v[0]))

    if phase == 0:  # APPROACH_HIGH
        dist_behind = float(np.linalg.norm(ee_xy - behind_xy))
        if dist_behind < 0.022 and ee_z > 0.105:
            phase = 1
        target_xy = ee_xy + np.clip(behind_xy - ee_xy, -0.055, 0.055)
        action = np.array([target_xy[0], target_xy[1], Z_HIGH], dtype=np.float32)
    elif phase == 1:  # DESCEND
        if ee_z <= Z_PUSH + 0.012:
            phase = 2
        action = np.array([behind_xy[0], behind_xy[1], Z_PUSH], dtype=np.float32)
    else:  # PUSH
        # 若推头滑过木块或侧偏太大，自动抬升重新绕后对准
        if along < 0.012 or lateral > 0.052 or ee_z > 0.085:
            phase = 0
            action = np.array([ee_xy[0], ee_xy[1], Z_HIGH], dtype=np.float32)
        else:
            step_ahead = min(0.058, max(0.032, dist * 0.45))
            # 轻微纠偏使推头始终压住木块中轴
            push_xy = _clip_xy(obj_xy - 0.025 * dir_v + step_ahead * dir_v)
            delta_xy = push_xy - ee_xy
            norm_d = float(np.linalg.norm(delta_xy))
            if norm_d > 0.052:
                delta_xy = delta_xy / norm_d * 0.052
            nxt_xy = _clip_xy(ee_xy + delta_xy)
            action = np.array([nxt_xy[0], nxt_xy[1], Z_PUSH], dtype=np.float32)

    # 极轻量扰动让演示轨迹分布更丰富且稳定
    noise = rng.normal(0.0, [0.0025, 0.0025, 0.0015]).astype(np.float32)
    action = np.clip(action + noise, ACTION_LOW, ACTION_HIGH).astype(np.float32)
    return phase, action


def generate_demos(task: ArmPushTask, limit: int | None = None) -> list[Episode]:
    """用确定性 3D 脚本专家生成指定数量的成功演示轨迹。"""
    target_n = DEFAULT_DEMO_COUNT if limit is None else int(limit)
    if target_n <= 0:
        return []
    sim = ArmPushSim()
    rng = np.random.default_rng(DEMO_SEED)
    episodes: list[Episode] = []
    # 多采候选初始状态以跳过极少数边角未成功的尝试，保证所有演示均为高质量成功轨迹
    pool = task.sample_inits(max(target_n * 2, target_n + 20), seed=DEMO_SEED)
    max_steps = task.spec.max_steps
    try:
        for cand_idx, init in enumerate(pool):
            if len(episodes) >= target_n:
                break
            first = sim.reset([init])
            frames = [first.frames[0]]
            progs = [float(first.progress[0])]
            succs = [bool(first.success[0])]
            ee_list = [first.labels["ee_pos"][0]]
            obj_list = [first.labels["obj_pose"][0]]
            goal_list = [first.labels["goal_pos"][0]]
            actions: list[np.ndarray] = []

            phase = 0
            succeeded_at: int | None = None
            cur_ee = first.labels["ee_pos"][0]
            cur_obj = first.labels["obj_pose"][0][:2]
            cur_goal = first.labels["goal_pos"][0]

            for t in range(max_steps):
                if succeeded_at is not None and t >= succeeded_at + EXTRA_LINGER:
                    break
                if succeeded_at is not None:
                    # 成功后原地稳住推头记录成功驻留帧
                    act = np.clip(cur_ee, ACTION_LOW, ACTION_HIGH).astype(np.float32)
                else:
                    phase, act = _expert_step(phase, cur_ee, cur_obj, cur_goal, rng)
                res = sim.step(act[None])
                actions.append(act)
                frames.append(res.frames[0])
                progs.append(float(res.progress[0]))
                ok = bool(res.success[0])
                succs.append(ok)
                cur_ee = res.labels["ee_pos"][0]
                cur_obj = res.labels["obj_pose"][0][:2]
                cur_goal = res.labels["goal_pos"][0]
                ee_list.append(cur_ee)
                obj_list.append(res.labels["obj_pose"][0])
                goal_list.append(cur_goal)
                if ok and succeeded_at is None:
                    succeeded_at = t + 1

            if succeeded_at is None:
                continue
            idx = len(episodes)
            episodes.append(
                Episode(
                    frames=np.stack(frames),
                    actions=np.stack(actions).astype(np.float32),
                    progress=np.array(progs, dtype=np.float32),
                    success=np.array(succs, dtype=bool),
                    labels={
                        "ee_pos": np.stack(ee_list).astype(np.float32),
                        "obj_pose": np.stack(obj_list).astype(np.float32),
                        "goal_pos": np.stack(goal_list).astype(np.float32),
                    },
                    meta={
                        "source": "demo",
                        "index": idx,
                        "candidate": cand_idx,
                        "labeled": True,
                        "init": task.encode_init(init),
                    },
                )
            )
    finally:
        sim.close()
    if len(episodes) < target_n:
        raise RuntimeError(f"armpush 专家演示仅收集到 {len(episodes)}/{target_n} 条成功轨迹")
    return episodes
