"""仿真器模块：导出通用接口并提供统一的构造入口（real 或已登记的神经仿真器）。"""

from __future__ import annotations

import threading
from collections import OrderedDict

import torch

from roboarena.core.device import get_device
from roboarena.core.errors import RoboArenaError
from roboarena.sim.neural import NeuralSim
from roboarena.store.registry import checkpoint_path, get_artifact
from roboarena.store.workspace import Workspace
from roboarena.tasks.api import InitState, Simulator, StepResult, Task
from roboarena.worldmodel import WorldModel, build_worldmodel

__all__ = [
    "REAL",
    "InitState",
    "NeuralSim",
    "Simulator",
    "StepResult",
    "build_simulator",
    "clear_worldmodel_cache",
]

REAL = "real"

# 按 (sha256, device) 缓存只读的 eval 模式世界模型，避免遥操作/回放/开环诊断重复从磁盘反序列化权重（v0.4）
_WM_CACHE_MAXSIZE = 4
_WM_CACHE_LOCK = threading.Lock()
_WM_CACHE: OrderedDict[tuple[str, str], WorldModel] = OrderedDict()


def clear_worldmodel_cache() -> None:
    """清空进程内世界模型权重缓存（测试或释放显存时调用）。"""
    with _WM_CACHE_LOCK:
        _WM_CACHE.clear()


def _load_cached_worldmodel(
    ws: Workspace,
    task: Task,
    sim_name: str,
    target_device: torch.device,
) -> tuple[str, str, WorldModel]:
    artifact = get_artifact(ws, sim_name, kind="worldmodel")
    if artifact.task != task.spec.name:
        raise RoboArenaError(f"世界模型 {sim_name} 属于任务 {artifact.task}，当前任务是 {task.spec.name}")
    cache_key = (artifact.sha256, str(target_device)) if artifact.sha256 else None
    if cache_key is not None:
        with _WM_CACHE_LOCK:
            cached = _WM_CACHE.get(cache_key)
            if cached is not None:
                _WM_CACHE.move_to_end(cache_key)
                return artifact.name, artifact.backend, cached
    model = build_worldmodel(
        artifact.backend,
        task.spec,
        artifact.params,
        checkpoint_path(ws, artifact),
        device=target_device,
    )
    if cache_key is not None:
        with _WM_CACHE_LOCK:
            _WM_CACHE[cache_key] = model
            _WM_CACHE.move_to_end(cache_key)
            while len(_WM_CACHE) > _WM_CACHE_MAXSIZE:
                _WM_CACHE.popitem(last=False)
    return artifact.name, artifact.backend, model


def build_simulator(
    ws: Workspace,
    task: Task,
    sim_name: str,
    *,
    device: torch.device | None = None,
    record_timings: bool = False,
    track_drift: bool = False,
    reencode_every: int = 0,
) -> Simulator:
    """按名称构造仿真器：real 返回任务的真实仿真器，其余从注册表加载世界模型并包装为 NeuralSim。"""
    if sim_name == REAL:
        return task.make_real_sim()
    target_device = device if device is not None else get_device()
    art_name, art_backend, model = _load_cached_worldmodel(ws, task, sim_name, target_device)
    return NeuralSim(
        task,
        model,
        name=art_name,
        backend=art_backend,
        device=target_device,
        record_timings=record_timings,
        track_drift=track_drift,
        reencode_every=reencode_every,
    )
