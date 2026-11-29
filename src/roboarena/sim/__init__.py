"""仿真器模块：导出通用接口并提供统一的构造入口（real 或已登记的神经仿真器）。"""

from __future__ import annotations

import torch

from roboarena.core.errors import RoboArenaError
from roboarena.sim.neural import NeuralSim
from roboarena.store.registry import checkpoint_path, get_artifact
from roboarena.store.workspace import Workspace
from roboarena.tasks.api import InitState, Simulator, StepResult, Task
from roboarena.worldmodel import build_worldmodel

__all__ = ["REAL", "InitState", "NeuralSim", "Simulator", "StepResult", "build_simulator"]

REAL = "real"


def build_simulator(
    ws: Workspace,
    task: Task,
    sim_name: str,
    *,
    device: torch.device | None = None,
    record_timings: bool = False,
) -> Simulator:
    """按名称构造仿真器：real 返回任务的真实仿真器，其余从注册表加载世界模型并包装为 NeuralSim。"""
    if sim_name == REAL:
        return task.make_real_sim()
    artifact = get_artifact(ws, sim_name, kind="worldmodel")
    if artifact.task != task.spec.name:
        raise RoboArenaError(f"世界模型 {sim_name} 属于任务 {artifact.task}，当前任务是 {task.spec.name}")
    model = build_worldmodel(
        artifact.backend,
        task.spec,
        artifact.params,
        checkpoint_path(ws, artifact),
        device=device,
    )
    return NeuralSim(
        task,
        model,
        name=artifact.name,
        backend=artifact.backend,
        device=device,
        record_timings=record_timings,
    )
