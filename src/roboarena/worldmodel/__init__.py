"""世界模型注册表。后端按名称注册，新增模型后端（如扩散模型 FR-W5）只实现 WorldModel 接口并注册即可。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch

from roboarena.core.device import get_device
from roboarena.core.errors import NotFoundError, RoboArenaError
from roboarena.tasks.api import TaskSpec
from roboarena.worldmodel.api import WorldModel
from roboarena.worldmodel.diffusion import DIFFUSION_PARAMS, DiffusionWorldModel
from roboarena.worldmodel.hybrid import HYBRID_PARAMS, HybridWorldModel
from roboarena.worldmodel.latent import LATENT_PARAMS, LatentWorldModel

__all__ = [
    "DiffusionWorldModel",
    "HybridWorldModel",
    "LatentWorldModel",
    "WorldModel",
    "build_worldmodel",
    "list_worldmodel_backends",
    "register_worldmodel_backend",
]

# 构造函数：(任务规格, 构造参数, 检查点路径或 None, 目标设备) → 世界模型
WorldModelBuilder = Callable[[TaskSpec, Mapping[str, Any], Path | None, torch.device], WorldModel]


def _coerce_param(key: str, value: Any) -> Any:
    if key == "use_success_head":
        return bool(value)
    if key == "latent_bound":
        return float(value)
    if key == "diffusion_init":
        return str(value)
    return int(value)


def _build_latent(
    spec: TaskSpec,
    params: Mapping[str, Any],
    checkpoint: Path | None,
    device: torch.device,
) -> WorldModel:
    kwargs = {key: _coerce_param(key, params[key]) for key in LATENT_PARAMS if key in params}
    label_stats = params.get("label_stats")
    model = LatentWorldModel(spec, **kwargs, label_stats=label_stats)
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    model.to(device).eval()
    return model


def _build_diffusion(
    spec: TaskSpec,
    params: Mapping[str, Any],
    checkpoint: Path | None,
    device: torch.device,
) -> WorldModel:
    kwargs = {key: _coerce_param(key, params[key]) for key in DIFFUSION_PARAMS if key in params}
    label_stats = params.get("label_stats")
    model = DiffusionWorldModel(spec, **kwargs, label_stats=label_stats)
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    model.to(device).eval()
    return model


def _build_hybrid(
    spec: TaskSpec,
    params: Mapping[str, Any],
    checkpoint: Path | None,
    device: torch.device,
) -> WorldModel:
    kwargs = {key: _coerce_param(key, params[key]) for key in HYBRID_PARAMS if key in params}
    label_stats = params.get("label_stats")
    model = HybridWorldModel(spec, **kwargs, label_stats=label_stats)
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    model.to(device).eval()
    return model


_BACKENDS: dict[str, WorldModelBuilder] = {
    "latent": _build_latent,
    "diffusion": _build_diffusion,
    "hybrid": _build_hybrid,
}


def register_worldmodel_backend(backend: str, builder: WorldModelBuilder) -> None:
    _BACKENDS[backend] = builder


def list_worldmodel_backends() -> list[str]:
    return sorted(_BACKENDS)


def build_worldmodel(
    backend: str,
    spec: TaskSpec,
    params: Mapping[str, Any],
    checkpoint: Path | None,
    *,
    device: torch.device | None = None,
) -> WorldModel:
    if backend not in _BACKENDS:
        raise NotFoundError(
            f"没有名为 {backend} 的世界模型后端。已注册：{'、'.join(list_worldmodel_backends())}"
        )
    if checkpoint is None and backend in ("latent", "diffusion", "hybrid"):
        raise RoboArenaError(f"{backend} 世界模型需要检查点文件")
    return _BACKENDS[backend](spec, params, checkpoint, device or get_device())
