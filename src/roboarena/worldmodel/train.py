"""世界模型训练循环（FR-W1、FR-W2、FR-M3、v0.5 长视野增强）。

支持三种后端（latent、diffusion、hybrid）与两种训练模式：
1. 联合单阶段训练（v0.3/v0.4 兼容默认模式）；
2. 两阶段解耦训练（v0.5 two_stage=True，hybrid 默认启用）：
   - 阶段一：训练视觉表征/渲染与判定头（对 hybrid 采用跨帧外观-状态解耦与前景运动加权）；
   - 预编码阶段：冻结表征一次性预编码全量训练集，大幅提速阶段二；
   - 阶段二：在冻结流形上训练长视野动力学（课程展开 rollout_schedule、Scheduled Sampling、
     隐噪声注入、解除 readout 梯度截断与 EMA 权重平滑）。
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from roboarena.config import Config, WorldModelConfig, load_config
from roboarena.core.device import get_device
from roboarena.core.errors import ConflictError, NotFoundError, RoboArenaError
from roboarena.core.log import get_logger
from roboarena.core.seeding import derive_seed, make_rng
from roboarena.data.dataset import Dataset, load_dataset
from roboarena.data.frames import FrameStore, WorldModelBatch
from roboarena.store.registry import Artifact, get_artifact, register_artifact
from roboarena.store.runs import Run, resume_run, start_run, truncate_metrics
from roboarena.store.workspace import Workspace
from roboarena.tasks import get_task
from roboarena.worldmodel.diffusion import DIFFUSION_PARAMS, DiffusionWorldModel
from roboarena.worldmodel.hybrid import HYBRID_PARAMS, HybridWorldModel
from roboarena.worldmodel.latent import LATENT_PARAMS, LatentWorldModel, psnr_from_mse

TrainableWorldModel = LatentWorldModel | DiffusionWorldModel | HybridWorldModel

log = get_logger(__name__)

StepHook = Callable[[int], None]


def _lr_at(step: int, base: float, warmup: int, total: int) -> float:
    if warmup > 0 and step < warmup:
        return base * (step + 1) / warmup
    return base * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(total - warmup, 1)))


def _save_atomic(obj: Any, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    tmp.rename(path)


def _cpu_state(net: torch.nn.Module) -> dict[str, Tensor]:
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


def _get_artifact_or_none(ws: Workspace, name: str) -> Artifact | None:
    try:
        return get_artifact(ws, name)
    except NotFoundError:
        return None


def _extract_label_stats(dataset: Dataset) -> dict[str, dict[str, list[float]]]:
    stats = dataset.manifest.get("stats", {})
    out: dict[str, dict[str, list[float]]] = {}
    for key, val in stats.items():
        if key.startswith("labels.") and isinstance(val, dict):
            out[key.removeprefix("labels.")] = {
                "mean": [float(x) for x in val["mean"]],
                "std": [float(x) for x in val["std"]],
            }
    return out


def _field_meta(model: TrainableWorldModel, name: str) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    if isinstance(model, HybridWorldModel):
        return model.codec.field_meta(name)
    return model.readout.field_meta(name)


@contextmanager
def _freeze_params(*modules: torch.nn.Module):
    """临时冻结指定子模块的参数梯度（保留对输入张量的梯度反传）。"""
    params = [p for m in modules for p in m.parameters()]
    prev = [p.requires_grad for p in params]
    for p in params:
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p, g in zip(params, prev, strict=True):
            p.requires_grad_(g)


class _EMAWeights:
    """轻量指数滑动平均权重（只对浮点参数/缓冲做平滑，其余缓冲直接同步）。"""

    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.decay = float(decay)
        self.shadow: dict[str, Tensor] = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def update(self, model: torch.nn.Module) -> None:
        d = self.decay
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
                else:
                    self.shadow[k].copy_(v.detach())

    def cpu_state(self) -> dict[str, Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.shadow.items()}

    def load_state(self, state: dict[str, Tensor], device: torch.device) -> None:
        self.shadow = {k: v.to(device=device).clone() for k, v in state.items()}

    @contextmanager
    def applied(self, model: torch.nn.Module):
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow)
        try:
            yield
        finally:
            model.load_state_dict(backup)


def _progress_readout_loss(
    model: TrainableWorldModel,
    raw: dict[str, Any],
    progress_flat: Tensor,
) -> Tensor:
    total = progress_flat.new_zeros(())
    valid_p = torch.isfinite(progress_flat)
    if valid_p.any():
        target_p = progress_flat[valid_p].clamp(0.0, 1.0)
        pred_p = raw["progress"][valid_p]
        err = F.smooth_l1_loss(pred_p, target_p, beta=0.05, reduction="none")
        # 高进度帧更稀少且直接影响成功判定，给适度更高权重（任务无关）
        weight = torch.where(target_p >= 0.85, 2.0, 1.0)
        total = total + (err * weight).sum() / weight.sum()

        if "success_logit" in raw:
            target_ok = (target_p > model.spec.success_threshold).float()
            pos_w = target_ok.new_tensor(20.0)
            bce = F.binary_cross_entropy_with_logits(
                raw["success_logit"][valid_p], target_ok, pos_weight=pos_w
            )
            total = total + 0.25 * bce
    return total


def _readout_loss(
    model: LatentWorldModel | DiffusionWorldModel,
    z_flat: Tensor,
    progress_flat: Tensor,
    labels_flat: dict[str, Tensor],
) -> Tensor:
    raw = model.read_raw(z_flat)
    total = _progress_readout_loss(model, raw, progress_flat)

    for name in sorted(model.spec.label_fields):
        if name not in labels_flat:
            continue
        target = labels_flat[name]  # [N, D]
        _, lin_idx, ang_idx = model.readout.field_meta(name)
        part = raw["labels"][name]
        if lin_idx:
            mean, std = model.readout.field_stats(name)
            y_lin = target[:, list(lin_idx)]
            mask = torch.isfinite(y_lin)
            if mask.any():
                y_norm = (torch.where(mask, y_lin, mean) - mean) / std
                err_lin = F.smooth_l1_loss(part["linear"], y_norm, beta=0.1, reduction="none")
                total = total + 0.25 * (err_lin * mask.float()).sum() / mask.float().sum()
        if ang_idx:
            y_ang = target[:, list(ang_idx)]
            mask = torch.isfinite(y_ang)
            if mask.any():
                safe_ang = torch.where(mask, y_ang, torch.zeros_like(y_ang))
                err_sin = F.mse_loss(part["sin"], torch.sin(safe_ang), reduction="none")
                err_cos = F.mse_loss(part["cos"], torch.cos(safe_ang), reduction="none")
                total = total + 0.25 * ((err_sin + err_cos) * mask.float()).sum() / mask.float().sum()
    return total


def _motion_weighted_mse(pred: Tensor, target: Tensor, prev: Tensor, motion_boost: float = 8.0) -> Tensor:
    """带运动显著性加权的像素 MSE：提高相邻帧或跨帧发生变化的前景区域权重，不把稀疏前景抹成纯背景。"""
    changed = (target - prev).abs().amax(dim=-3, keepdim=True) > 0.02
    weight = 1.0 + motion_boost * changed.float()
    return (((pred - target) ** 2) * weight).mean()


def _curriculum_horizon(
    schedule: list[int],
    default_h: int,
    stage_step: int,
    stage_total: int,
    max_allowed: int,
) -> int:
    """按课程表返回当前训练步应采用的展开视野 H（并按数据集最长可用回合安全裁剪）。"""
    if not schedule:
        return max(1, min(default_h, max_allowed))
    frac = stage_step / max(stage_total, 1)
    idx = min(int(frac * len(schedule)), len(schedule) - 1)
    return max(1, min(int(schedule[idx]), max_allowed))


def _ss_prob(max_prob: float, stage_step: int, stage_total: int) -> float:
    if max_prob <= 0.0:
        return 0.0
    return float(max_prob * min(stage_step / max(stage_total, 1), 1.0))


def _compute_hybrid_batch_losses(
    model: HybridWorldModel,
    batch: WorldModelBatch,
    wc: WorldModelConfig,
    device: torch.device,
    *,
    rng: np.random.Generator | None = None,
) -> dict[str, Tensor]:
    """hybrid 后端的单步联合损失（用于单测或非两阶段冒烟）；正式训练优先走专用两阶段引擎。"""
    k = model.context_frames
    h_steps = batch.frames.shape[1] - k
    frames_t = torch.from_numpy(batch.frames).to(device)
    frames_f = frames_t.permute(0, 1, 4, 2, 3).float() / 255.0  # [B, K+H, 3, H, W]
    actions_t = torch.from_numpy(batch.actions).to(device)
    progress_t = torch.from_numpy(batch.progress).to(device)
    labels_t = {name: torch.from_numpy(val).to(device) for name, val in batch.labels.items()}

    b, seq_len = frames_t.shape[:2]
    x_flat = frames_f.reshape(b * seq_len, *frames_f.shape[2:])
    s_enc, app_enc = model.encode_frames_float(x_flat)
    s_enc = s_enc.reshape(b, seq_len, model.state_dim)
    app_enc = app_enc.reshape(b, seq_len, model.appearance_dim)

    labels_flat = {name: val.reshape(b * seq_len, -1) for name, val in labels_t.items()}
    s_gt_flat, s_mask_flat = model.codec.pack_labels(labels_flat)
    s_gt = s_gt_flat.reshape(b, seq_len, model.state_dim)
    s_mask = s_mask_flat.reshape(b, seq_len, model.state_dim)

    enc_loss = model.codec.state_loss(s_enc, s_gt, s_mask)

    # 跨帧外观渲染：用窗口首帧外观渲染全部帧，鼓励外观只编码静态背景
    app_ref = app_enc[:, 0:1].expand(-1, seq_len, -1)
    s_for_render = torch.where(s_mask, s_gt, s_enc.detach())
    recon_f = model.renderer(
        s_for_render.reshape(b * seq_len, model.state_dim),
        app_ref.reshape(b * seq_len, model.appearance_dim),
    ).reshape_as(frames_f)
    recon_loss = _motion_weighted_mse(
        recon_f, frames_f, frames_f[:, 0:1].expand_as(frames_f), motion_boost=6.0
    )

    # 低维多步状态动力学
    s_target_all = torch.where(s_mask, s_gt, s_enc.detach()).detach()
    s_win = s_target_all[:, :k]
    app_dyn = app_enc[:, 0].detach()
    noise_rng = rng if rng is not None else make_rng(0, "wm:hybrid_noise")
    if wc.latent_noise_std > 0.0:
        eps_np = noise_rng.standard_normal(size=tuple(s_win.shape)).astype(np.float32) * wc.latent_noise_std
        s_win = model.codec.project_state(
            s_win + torch.from_numpy(eps_np).to(device=device, dtype=s_win.dtype)
        )

    dyn_loss = frames_f.new_zeros(())
    pixel_loss = frames_f.new_zeros(())
    s_preds: list[Tensor] = []
    with _freeze_params(model.renderer):
        for m in range(h_steps):
            a_win = actions_t[:, m : m + k]
            s_next = model.predict_state(s_win, a_win, app_dyn)
            dyn_loss = dyn_loss + model.codec.state_loss(s_next, s_target_all[:, k + m])
            if m in (0, h_steps - 1):
                pred_img = model.renderer(s_next, app_dyn)
                pixel_loss = pixel_loss + F.mse_loss(pred_img, frames_f[:, k + m])
            s_preds.append(s_next)
            s_win = torch.cat([s_win[:, 1:], s_next.unsqueeze(1)], dim=1)
    dyn_loss = dyn_loss / h_steps
    pixel_loss = pixel_loss / (2 if h_steps > 1 else 1)

    read_raw = model.readout(
        s_target_all.reshape(b * seq_len, model.state_dim),
        app_ref.detach().reshape(b * seq_len, model.appearance_dim),
    )
    readout_loss = _progress_readout_loss(model, read_raw, progress_t.reshape(b * seq_len))
    if wc.dynamics_readout_weight > 0.0:
        s_pred_stack = torch.stack(s_preds, dim=1)
        with _freeze_params(model.readout):
            pred_raw = model.readout(
                s_pred_stack.reshape(b * h_steps, model.state_dim),
                app_dyn.unsqueeze(1).expand(-1, h_steps, -1).reshape(b * h_steps, model.appearance_dim),
            )
            readout_loss = readout_loss + wc.dynamics_readout_weight * _progress_readout_loss(
                model, pred_raw, progress_t[:, k:].reshape(b * h_steps)
            )

    total = (
        wc.recon_weight * 10.0 * recon_loss
        + wc.latent_weight * (enc_loss + dyn_loss)
        + wc.pixel_weight * 5.0 * pixel_loss
        + wc.readout_weight * readout_loss
    )
    return {
        "loss": total,
        "recon_loss": recon_loss,
        "latent_loss": enc_loss + dyn_loss,
        "pixel_loss": pixel_loss,
        "readout_loss": readout_loss,
    }


def compute_batch_losses(
    model: TrainableWorldModel,
    batch: WorldModelBatch,
    wc: WorldModelConfig,
    device: torch.device,
    *,
    rng: np.random.Generator | None = None,
    ss_prob: float = 0.0,
) -> dict[str, Tensor]:
    """计算一个序列批的自编码重建、隐空间多步预测、解码像素预测与任务判定头损失。"""
    if isinstance(model, HybridWorldModel):
        return _compute_hybrid_batch_losses(model, batch, wc, device, rng=rng)

    k = model.context_frames
    h_steps = batch.frames.shape[1] - k
    frames_t = torch.from_numpy(batch.frames).to(device)  # [B, K+H, H_img, W_img, 3] uint8
    frames_f = frames_t.permute(0, 1, 4, 2, 3).float() / 255.0  # [B, K+H, 3, H_img, W_img]
    actions_t = torch.from_numpy(batch.actions).to(device)  # [B, K+H-1, A]
    progress_t = torch.from_numpy(batch.progress).to(device)  # [B, K+H]
    labels_t = {name: torch.from_numpy(val).to(device) for name, val in batch.labels.items()}

    b, seq_len = frames_t.shape[:2]
    z_true = model.encode(frames_t)  # [B, K+H, C, h, w]
    _, _, c, gh, gw = z_true.shape

    # 1) 自编码重建损失（纯 MSE，静态目标与运动前景同等精确重建）
    recon_f = model.decode_float(z_true.reshape(b * seq_len, c, gh, gw)).reshape_as(frames_f)
    recon_loss = F.mse_loss(recon_f, frames_f)

    # 2) 多步自回归隐空间预测 + 解码像素损失
    z_detached = z_true.detach()
    z_win = z_detached[:, :k]
    noise_rng = rng if rng is not None else make_rng(0, "wm:step_noise")
    if wc.latent_noise_std > 0.0:
        eps_np = noise_rng.standard_normal(size=tuple(z_win.shape)).astype(np.float32) * wc.latent_noise_std
        z_win = z_win + torch.from_numpy(eps_np).to(device=device, dtype=z_win.dtype)

    latent_loss = z_true.new_zeros(())
    pixel_loss = z_true.new_zeros(())
    z_preds: list[Tensor] = []

    with _freeze_params(model.decoder):
        for m in range(h_steps):
            a_win = actions_t[:, m : m + k]  # [B, K, A]
            z_target = z_detached[:, k + m]
            if isinstance(model, DiffusionWorldModel):
                z_pred = model.predict_train_step(z_win, a_win, z_target, noise_rng)
            else:
                z_pred = model.predict(z_win, a_win)  # [B, C, h, w]
            latent_loss = latent_loss + F.mse_loss(z_pred, z_target)
            pred_img = model.decode_float(z_pred)
            target_img = frames_f[:, k + m]
            prev_img = frames_f[:, k + m - 1]
            pixel_loss = pixel_loss + _motion_weighted_mse(pred_img, target_img, prev_img, motion_boost=8.0)
            z_preds.append(z_pred)

            # Scheduled Sampling：控制进入下一步窗口的是 z_pred 还是真值 z_target
            next_in = z_pred
            if ss_prob > 0.0 and m + 1 < h_steps:
                use_pred = torch.from_numpy(noise_rng.random(b) < ss_prob).to(device=device)
                next_in = torch.where(use_pred.reshape(b, 1, 1, 1), z_pred, z_target)
            z_win = torch.cat([z_win[:, 1:], next_in.unsqueeze(1)], dim=1)

    latent_loss = latent_loss / h_steps
    pixel_loss = pixel_loss / h_steps

    # 3) 任务判定头损失：默认截断隐状态梯度；开启 dynamics_readout_weight 时把冻结判定头的物理梯度反传给动力学（v0.5）
    readout_real = _readout_loss(
        model,
        z_detached.reshape(b * seq_len, c, gh, gw),
        progress_t.reshape(b * seq_len),
        {name: val.reshape(b * seq_len, -1) for name, val in labels_t.items()},
    )
    z_pred_stack_det = torch.stack(z_preds, dim=1).detach()  # [B, H, C, h, w]
    readout_pred_det = _readout_loss(
        model,
        z_pred_stack_det.reshape(b * h_steps, c, gh, gw),
        progress_t[:, k:].reshape(b * h_steps),
        {name: val[:, k:].reshape(b * h_steps, -1) for name, val in labels_t.items()},
    )
    readout_loss = readout_real + 0.1 * readout_pred_det

    if wc.dynamics_readout_weight > 0.0:
        z_pred_stack = torch.stack(z_preds, dim=1)  # 保留通向 dynamics / denoiser 的梯度
        with _freeze_params(model.readout):
            dyn_readout = _readout_loss(
                model,
                z_pred_stack.reshape(b * h_steps, c, gh, gw),
                progress_t[:, k:].reshape(b * h_steps),
                {name: val[:, k:].reshape(b * h_steps, -1) for name, val in labels_t.items()},
            )
        readout_loss = readout_loss + wc.dynamics_readout_weight * dyn_readout

    total = (
        wc.recon_weight * 10.0 * recon_loss
        + wc.latent_weight * latent_loss
        + wc.pixel_weight * 10.0 * pixel_loss
        + wc.readout_weight * readout_loss
    )
    return {
        "loss": total,
        "recon_loss": recon_loss,
        "latent_loss": latent_loss,
        "pixel_loss": pixel_loss,
        "readout_loss": readout_loss,
    }


def _sample_frame_pairs(
    store: FrameStore,
    rng: np.random.Generator,
    batch: int,
    *,
    high_progress_prob: float = 0.0,
    labeled_only: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """从同回合随机采样成对帧索引 (idx_t, idx_ref)，用于 Stage 1 跨帧外观解耦与前景加权重建。"""
    n_eps = store.n_episodes
    ep_valid = np.ones(n_eps, dtype=bool)
    if labeled_only and store.labels:
        first_label = next(iter(store.labels.values()))
        for i in range(n_eps):
            s = int(store.starts[i])
            if not np.isfinite(first_label[s]).all():
                ep_valid[i] = False
    valid_eps = np.flatnonzero(ep_valid)
    if len(valid_eps) == 0:
        valid_eps = np.arange(n_eps)

    weights = (store.lengths[valid_eps] + 1).astype(np.float64)
    probs = weights / weights.sum()

    n_hp = 0
    hp_idx = np.empty(0, dtype=np.int64)
    hp_ref = np.empty(0, dtype=np.int64)
    if high_progress_prob > 0.0 and len(store.progress) == len(store.frames):
        cand_ep, cand_t = store._high_progress_anchors(1, 0.75)
        if labeled_only:
            keep = ep_valid[cand_ep]
            cand_ep, cand_t = cand_ep[keep], cand_t[keep]
        if len(cand_ep) > 0:
            n_hp = min(batch, round(batch * high_progress_prob))
            pick = rng.integers(0, len(cand_ep), size=n_hp)
            e_hp = cand_ep[pick]
            t_hp = cand_t[pick] + 1
            ref_hp = rng.integers(0, store.lengths[e_hp] + 1)
            hp_idx = store.starts[e_hp] + t_hp
            hp_ref = store.starts[e_hp] + ref_hp

    n_uni = batch - n_hp
    chosen = rng.choice(valid_eps, size=n_uni, p=probs)
    t_uni = rng.integers(0, store.lengths[chosen] + 1)
    ref_uni = rng.integers(0, store.lengths[chosen] + 1)
    uni_idx = store.starts[chosen] + t_uni
    uni_ref = store.starts[chosen] + ref_uni

    if n_hp > 0:
        return np.concatenate([uni_idx, hp_idx]), np.concatenate([uni_ref, hp_ref])
    return uni_idx, uni_ref


def _sample_window_indices(
    store: FrameStore,
    rng: np.random.Generator,
    batch: int,
    k_ctx: int,
    h_steps: int,
    *,
    high_progress_prob: float = 0.0,
    valid_ep_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """采样窗口索引，返回 (ep [B], frame_idx [B, K+H], act_idx [B, K+H-1])。"""
    valid_counts = np.maximum(store.lengths - h_steps + 1, 0).copy()
    if valid_ep_mask is not None:
        valid_counts = np.where(valid_ep_mask, valid_counts, 0)
    total_valid = int(valid_counts.sum())
    if total_valid <= 0:
        raise ValueError(f"没有任何有效回合的长度达到 rollout_steps={h_steps}")
    probs = valid_counts / total_valid

    n_hp = 0
    hp_ep = np.empty(0, dtype=np.int64)
    hp_t = np.empty(0, dtype=np.int64)
    if high_progress_prob > 0.0:
        cand_ep, cand_t = store._high_progress_anchors(h_steps, 0.75)
        if valid_ep_mask is not None and len(cand_ep) > 0:
            keep = valid_ep_mask[cand_ep]
            cand_ep, cand_t = cand_ep[keep], cand_t[keep]
        if len(cand_ep) > 0:
            n_hp = min(batch, round(batch * high_progress_prob))
            picked = rng.integers(0, len(cand_ep), size=n_hp)
            hp_ep, hp_t = cand_ep[picked], cand_t[picked]

    n_uni = batch - n_hp
    uni_ep = rng.choice(store.n_episodes, size=n_uni, p=probs)
    uni_t = rng.integers(0, valid_counts[uni_ep])
    ep = np.concatenate([uni_ep, hp_ep]) if n_hp > 0 else uni_ep
    t = np.concatenate([uni_t, hp_t]) if n_hp > 0 else uni_t

    start = store.starts[ep]
    frame_offsets = np.arange(1 - k_ctx, h_steps + 1)[None]
    act_offsets = np.arange(1 - k_ctx, h_steps)[None]
    frame_idx = start[:, None] + np.maximum(t[:, None] + frame_offsets, 0)
    act_idx = start[:, None] + np.maximum(t[:, None] + act_offsets, 0)
    return ep, frame_idx, act_idx


def _stage1_latent_step(
    model: LatentWorldModel | DiffusionWorldModel,
    store: FrameStore,
    wc: WorldModelConfig,
    device: torch.device,
    rng: np.random.Generator,
) -> dict[str, Tensor]:
    """latent/diffusion 阶段一：训练自编码器与判定头（含前景显著性加权与适度几何感知梯度）。"""
    idx_t, idx_ref = _sample_frame_pairs(store, rng, wc.batch * 2, high_progress_prob=wc.high_progress_prob)
    fr_t = torch.from_numpy(store.frames[idx_t]).to(device).permute(0, 3, 1, 2).float() / 255.0
    fr_ref = torch.from_numpy(store.frames[idx_ref]).to(device).permute(0, 3, 1, 2).float() / 255.0
    prog_t = torch.from_numpy(store.progress[idx_t]).to(device)
    labels_t = {name: torch.from_numpy(val[idx_t]).to(device) for name, val in store.labels.items()}

    z = model.encoder(fr_t)  # [N, C, h, w]
    recon = model.decode_float(z)
    recon_plain = F.mse_loss(recon, fr_t)
    recon_fg = _motion_weighted_mse(recon, fr_t, fr_ref, motion_boost=6.0)
    recon_loss = 0.5 * recon_plain + 0.5 * recon_fg

    # 1) 独立训练判定头（截断 z 避免噪声破坏编码器）
    readout_head = _readout_loss(model, z.detach(), prog_t, labels_t)
    # 2) 用冻结判定头给编码器提供轻量几何监督，促使隐特征显式编码前景位姿与进度
    with _freeze_params(model.readout):
        enc_geo = _readout_loss(model, z, prog_t, labels_t)

    total = wc.recon_weight * 10.0 * recon_loss + wc.readout_weight * (readout_head + 0.1 * enc_geo)
    zero = total.new_zeros(())
    return {
        "loss": total,
        "recon_loss": recon_plain,
        "latent_loss": zero,
        "pixel_loss": recon_fg,
        "readout_loss": readout_head,
    }


def _stage1_hybrid_step(
    model: HybridWorldModel,
    store: FrameStore,
    wc: WorldModelConfig,
    device: torch.device,
    rng: np.random.Generator,
) -> dict[str, Tensor]:
    """hybrid 阶段一：训练视觉状态感知器、跨帧静态外观编码器、多尺度 FiLM 渲染器与状态判定头。"""
    idx_t, idx_ref = _sample_frame_pairs(
        store, rng, wc.batch * 2, high_progress_prob=wc.high_progress_prob, labeled_only=True
    )
    fr_t = torch.from_numpy(store.frames[idx_t]).to(device).permute(0, 3, 1, 2).float() / 255.0
    fr_ref = torch.from_numpy(store.frames[idx_ref]).to(device).permute(0, 3, 1, 2).float() / 255.0
    prog_t = torch.from_numpy(store.progress[idx_t]).to(device)
    labels_t = {name: torch.from_numpy(val[idx_t]).to(device) for name, val in store.labels.items()}

    s_pred = model.codec.project_state(model.state_encoder(fr_t))
    s_gt, s_mask = model.codec.pack_labels(labels_t)
    enc_loss = model.codec.state_loss(s_pred, s_gt, s_mask)

    # 跨帧静态外观提取：来自同回合随机另一帧 fr_ref，迫使 z_app 仅编码静态背景/目标区域
    z_app = model.appearance_encoder(fr_ref)
    s_render = torch.where(s_mask, s_gt, s_pred.detach())
    recon = model.renderer(s_render, z_app)
    recon_plain = F.mse_loss(recon, fr_t)
    recon_fg = _motion_weighted_mse(recon, fr_t, fr_ref, motion_boost=8.0)
    recon_loss = 0.3 * recon_plain + 0.7 * recon_fg

    # 状态判定头（使用真值状态 + 轻微高斯噪声增强抗闭环误差稳健性）
    s_for_read = s_render.detach()
    if wc.latent_noise_std > 0.0:
        eps_np = rng.standard_normal(size=tuple(s_for_read.shape)).astype(np.float32) * wc.latent_noise_std
        s_for_read = model.codec.project_state(
            s_for_read + torch.from_numpy(eps_np).to(device=device, dtype=s_for_read.dtype)
        )
    read_raw = model.readout(s_for_read, z_app.detach())
    readout_loss = _progress_readout_loss(model, read_raw, prog_t)

    total = (
        wc.recon_weight * 10.0 * recon_loss
        + wc.latent_weight * 2.0 * enc_loss
        + wc.readout_weight * readout_loss
    )
    return {
        "loss": total,
        "recon_loss": recon_plain,
        "latent_loss": enc_loss,
        "pixel_loss": recon_fg,
        "readout_loss": readout_loss,
    }


@torch.inference_mode()
def _preencode_latent_store(
    model: LatentWorldModel | DiffusionWorldModel,
    store: FrameStore,
    device: torch.device,
) -> np.ndarray:
    """用冻结编码器一次性把全部训练帧编码为紧凑 float16 隐张量，供阶段二高速训练动力学。"""
    was_training = model.training
    model.eval()
    try:
        n = len(store.frames)
        chunk = 256
        out: np.ndarray | None = None
        for start in range(0, n, chunk):
            fr = torch.from_numpy(store.frames[start : start + chunk]).to(device).unsqueeze(1)
            z = model.encode(fr)[:, 0].cpu().numpy().astype(np.float16)
            if out is None:
                out = np.empty((n, *z.shape[1:]), dtype=np.float16)
            out[start : start + len(z)] = z
        assert out is not None
        return out
    finally:
        if was_training:
            model.train()


@torch.inference_mode()
def _preencode_hybrid_store(
    model: HybridWorldModel,
    store: FrameStore,
    device: torch.device,
    *,
    pseudo_label_unlabeled: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """提取 hybrid 阶段二所需的紧凑状态序列 [N, D_s]、每回合首帧外观 [E, D_a] 与有效回合掩码 [E]。"""
    was_training = model.training
    model.eval()
    try:
        n = len(store.frames)
        states = np.zeros((n, model.state_dim), dtype=np.float32)
        valid_frames = np.zeros(n, dtype=bool)
        chunk = 256
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            lbl = {name: torch.from_numpy(val[start:end]).to(device) for name, val in store.labels.items()}
            s_gt, s_mask = model.codec.pack_labels(lbl)
            all_ok = s_mask.all(dim=-1)
            if pseudo_label_unlabeled and not bool(all_ok.all()):
                fr = torch.from_numpy(store.frames[start:end]).to(device).permute(0, 3, 1, 2).float() / 255.0
                s_est = model.codec.project_state(model.state_encoder(fr))
                merged = torch.where(s_mask, s_gt, s_est)
                states[start:end] = merged.cpu().numpy()
                valid_frames[start:end] = True
            else:
                states[start:end] = s_gt.cpu().numpy()
                valid_frames[start:end] = all_ok.cpu().numpy()

        # 每回合取第 0 帧外观（与 NeuralSim.reset() 保持一致）
        init_frames = store.frames[store.starts]
        ep_apps = np.zeros((store.n_episodes, model.appearance_dim), dtype=np.float32)
        for start in range(0, store.n_episodes, chunk):
            end = min(start + chunk, store.n_episodes)
            fr = torch.from_numpy(init_frames[start:end]).to(device).permute(0, 3, 1, 2).float() / 255.0
            ep_apps[start:end] = model.appearance_encoder(fr).cpu().numpy()

        ep_valid = np.ones(store.n_episodes, dtype=bool)
        for i in range(store.n_episodes):
            s = int(store.starts[i])
            e = s + int(store.lengths[i]) + 1
            if not valid_frames[s:e].all():
                ep_valid[i] = False
        return states, ep_apps, ep_valid
    finally:
        if was_training:
            model.train()


def _stage2_latent_step(
    model: LatentWorldModel | DiffusionWorldModel,
    store: FrameStore,
    cached_z: np.ndarray,
    wc: WorldModelConfig,
    device: torch.device,
    rng: np.random.Generator,
    *,
    h_steps: int,
    ss_prob: float,
) -> dict[str, Tensor]:
    """latent/diffusion 阶段二：基于预编码隐张量高速训练长视野动力学。"""
    k = model.context_frames
    _, frame_idx, act_idx = _sample_window_indices(
        store, rng, wc.batch, k, h_steps, high_progress_prob=wc.high_progress_prob
    )
    z_true = torch.from_numpy(cached_z[frame_idx]).to(device=device, dtype=torch.float32)  # [B, K+H, C, h, w]
    actions_t = torch.from_numpy(store.actions[act_idx]).to(device)  # [B, K+H-1, A]
    progress_t = torch.from_numpy(store.progress[frame_idx]).to(device)  # [B, K+H]
    labels_t = {name: torch.from_numpy(val[frame_idx]).to(device) for name, val in store.labels.items()}

    b = z_true.shape[0]
    z_win = z_true[:, :k]
    if wc.latent_noise_std > 0.0:
        eps_np = rng.standard_normal(size=tuple(z_win.shape)).astype(np.float32) * wc.latent_noise_std
        z_win = z_win + torch.from_numpy(eps_np).to(device=device, dtype=z_win.dtype)

    # 长视野时最多抽 4 个关键步解码监督像素（首、中、末），既锚定画质又省 3× 算力
    if h_steps <= 4:
        decode_steps = set(range(h_steps))
    else:
        decode_steps = {0, h_steps // 3, (2 * h_steps) // 3, h_steps - 1}

    latent_loss = z_true.new_zeros(())
    pixel_loss = z_true.new_zeros(())
    z_preds: list[Tensor] = []

    with _freeze_params(model.decoder):
        for m in range(h_steps):
            a_win = actions_t[:, m : m + k]
            z_target = z_true[:, k + m]
            if isinstance(model, DiffusionWorldModel):
                z_pred = model.predict_train_step(z_win, a_win, z_target, rng)
            else:
                z_pred = model.predict(z_win, a_win)
            latent_loss = latent_loss + F.mse_loss(z_pred, z_target)
            if m in decode_steps:
                pred_img = model.decode_float(z_pred)
                tgt_img = (
                    torch.from_numpy(store.frames[frame_idx[:, k + m]]).to(device).permute(0, 3, 1, 2).float()
                    / 255.0
                )
                prev_img = (
                    torch.from_numpy(store.frames[frame_idx[:, k + m - 1]])
                    .to(device)
                    .permute(0, 3, 1, 2)
                    .float()
                    / 255.0
                )
                pixel_loss = pixel_loss + _motion_weighted_mse(pred_img, tgt_img, prev_img, motion_boost=8.0)
            z_preds.append(z_pred)

            next_in = z_pred
            if ss_prob > 0.0 and m + 1 < h_steps:
                # 线性上升的 Scheduled Sampling：偶尔混合真值帮助早期稳定，后期全自回归
                use_gt = torch.from_numpy(rng.random(b) < (1.0 - ss_prob) * 0.25).to(device=device)
                next_in = torch.where(use_gt.reshape(b, 1, 1, 1), z_target, z_pred)
            z_win = torch.cat([z_win[:, 1:], next_in.unsqueeze(1)], dim=1)

    latent_loss = latent_loss / h_steps
    pixel_loss = pixel_loss / max(len(decode_steps), 1)

    readout_loss = z_true.new_zeros(())
    if wc.dynamics_readout_weight > 0.0:
        z_pred_stack = torch.stack(z_preds, dim=1)
        _, _, c, gh, gw = z_pred_stack.shape
        with _freeze_params(model.readout):
            readout_loss = _readout_loss(
                model,
                z_pred_stack.reshape(b * h_steps, c, gh, gw),
                progress_t[:, k:].reshape(b * h_steps),
                {name: val[:, k:].reshape(b * h_steps, -1) for name, val in labels_t.items()},
            )

    total = (
        wc.latent_weight * latent_loss
        + wc.pixel_weight * 10.0 * pixel_loss
        + wc.dynamics_readout_weight * readout_loss
    )
    return {
        "loss": total,
        "recon_loss": total.new_zeros(()),
        "latent_loss": latent_loss,
        "pixel_loss": pixel_loss,
        "readout_loss": readout_loss,
    }


def _stage2_hybrid_step(
    model: HybridWorldModel,
    store: FrameStore,
    cached_states: np.ndarray,
    cached_ep_app: np.ndarray,
    valid_ep_mask: np.ndarray,
    wc: WorldModelConfig,
    device: torch.device,
    rng: np.random.Generator,
    *,
    h_steps: int,
    ss_prob: float,
) -> dict[str, Tensor]:
    """hybrid 阶段二：在紧凑低维状态空间执行长视野多步展开物理动力学训练（极速且抗漂移）。"""
    k = model.context_frames
    # 低维向量计算极快，批量适度放大至至少 64 稳定梯度
    dyn_batch = max(wc.batch * 2, 64)
    ep, frame_idx, act_idx = _sample_window_indices(
        store,
        rng,
        dyn_batch,
        k,
        h_steps,
        high_progress_prob=wc.high_progress_prob,
        valid_ep_mask=valid_ep_mask,
    )
    s_true = torch.from_numpy(cached_states[frame_idx]).to(device)  # [B, K+H, D_s]
    actions_t = torch.from_numpy(store.actions[act_idx]).to(device)  # [B, K+H-1, A]
    app_t = torch.from_numpy(cached_ep_app[ep]).to(device)  # [B, D_a]
    progress_t = torch.from_numpy(store.progress[frame_idx[:, k:]]).to(device)  # [B, H]

    b = s_true.shape[0]
    s_win = s_true[:, :k]
    if wc.latent_noise_std > 0.0:
        eps_np = rng.standard_normal(size=tuple(s_win.shape)).astype(np.float32) * wc.latent_noise_std
        s_win = model.codec.project_state(
            s_win + torch.from_numpy(eps_np).to(device=device, dtype=s_win.dtype)
        )

    state_loss = s_true.new_zeros(())
    vel_loss = s_true.new_zeros(())
    s_preds: list[Tensor] = []

    for m in range(h_steps):
        a_win = actions_t[:, m : m + k]
        s_prev = s_win[:, -1]
        s_target = s_true[:, k + m]
        s_target_prev = s_true[:, k + m - 1]

        s_pred = model.predict_state(s_win, a_win, app_t)
        # 多步展开中给远端步同等/略高权重，抑制长视野漂移
        step_w = 1.0 + 0.5 * (m / max(h_steps - 1, 1))
        state_loss = state_loss + step_w * model.codec.state_loss(s_pred, s_target)
        vel_loss = vel_loss + F.smooth_l1_loss(s_pred - s_prev, s_target - s_target_prev, beta=0.05)
        s_preds.append(s_pred)

        next_in = s_pred
        if ss_prob > 0.0 and m + 1 < h_steps:
            # 早期可偶尔锚回真值，后期完全自回归
            use_gt = torch.from_numpy(rng.random(b) < (1.0 - ss_prob) * 0.25).to(device=device)
            next_in = torch.where(use_gt.reshape(b, 1), s_target, s_pred)
        s_win = torch.cat([s_win[:, 1:], next_in.unsqueeze(1)], dim=1)

    norm_w = sum(1.0 + 0.5 * (m / max(h_steps - 1, 1)) for m in range(h_steps))
    state_loss = state_loss / norm_w
    vel_loss = vel_loss / h_steps

    readout_loss = s_true.new_zeros(())
    if wc.dynamics_readout_weight > 0.0:
        s_pred_stack = torch.stack(s_preds, dim=1)
        with _freeze_params(model.readout):
            pred_raw = model.readout(
                s_pred_stack.reshape(b * h_steps, model.state_dim),
                app_t.unsqueeze(1).expand(-1, h_steps, -1).reshape(b * h_steps, model.appearance_dim),
            )
            readout_loss = _progress_readout_loss(model, pred_raw, progress_t.reshape(b * h_steps))

    total = state_loss + 0.5 * vel_loss + wc.dynamics_readout_weight * readout_loss
    return {
        "loss": total,
        "recon_loss": total.new_zeros(()),
        "latent_loss": state_loss,
        "pixel_loss": vel_loss,
        "readout_loss": readout_loss,
    }


@torch.inference_mode()
def evaluate_worldmodel_val(
    model: TrainableWorldModel,
    val_store: FrameStore,
    wc: WorldModelConfig,
    device: torch.device,
    seed: int,
    *,
    full_readout: bool = True,
) -> dict[str, Any]:
    """在验证集上评估：一步预测 vs 复制上一帧基线（FR-W1）与真实帧判定头误差（FR-W2）。"""
    was_training = model.training
    model.eval()
    try:
        k = model.context_frames
        h_steps = min(wc.rollout_steps, int(val_store.lengths.max()))
        val_rng = make_rng(seed, "wm:val")

        recon_mses: list[float] = []
        one_step_mses: list[float] = []
        copy_mses: list[float] = []
        rollout_mses: list[float] = []

        for _ in range(wc.val_batches):
            batch = val_store.worldmodel_batch(val_rng, wc.batch, k, h_steps)
            frames_t = torch.from_numpy(batch.frames).to(device)
            frames_f = frames_t.permute(0, 1, 4, 2, 3).float() / 255.0
            actions_t = torch.from_numpy(batch.actions).to(device)

            b, seq_len = frames_t.shape[:2]
            z_true = model.encode(frames_t)
            recon_f = (
                model.decode_float(z_true.reshape(b * seq_len, *z_true.shape[2:]))
                .reshape_as(frames_f)
                .clamp(0.0, 1.0)
            )
            recon_mses.append(float(F.mse_loss(recon_f, frames_f).item()))

            # 复制上一帧基线：第 K-1 帧直接当作第 K 帧的预测
            copy_mses.append(float(F.mse_loss(frames_f[:, k - 1], frames_f[:, k]).item()))

            z_win = z_true[:, :k]
            step_mses: list[float] = []
            for m in range(h_steps):
                z_pred = model.predict(z_win, actions_t[:, m : m + k])
                pred_img = model.decode_float(z_pred).clamp(0.0, 1.0)
                mse = float(F.mse_loss(pred_img, frames_f[:, k + m]).item())
                step_mses.append(mse)
                z_win = torch.cat([z_win[:, 1:], z_pred.unsqueeze(1)], dim=1)
            one_step_mses.append(step_mses[0])
            rollout_mses.append(float(np.mean(step_mses)))

        recon_mse = float(np.mean(recon_mses))
        one_step_mse = float(np.mean(one_step_mses))
        copy_mse = float(np.mean(copy_mses))
        rollout_mse = float(np.mean(rollout_mses))

        # 真实画面验证集上的判定头评估（FR-W2）
        n_total = len(val_store.frames)
        indices = np.arange(n_total) if full_readout else np.arange(min(n_total, wc.batch * wc.val_batches))
        chunk_size = max(wc.batch * 2, 64)

        prog_abs_sum = 0.0
        prog_count = 0
        high_abs_sum = 0.0
        high_count = 0
        tp = fp = fn = tn = 0
        label_err_sum: dict[str, float] = {name: 0.0 for name in model.spec.label_fields}
        label_count: dict[str, int] = {name: 0 for name in model.spec.label_fields}
        angle_err_sum: dict[str, float] = {name: 0.0 for name in model.spec.angle_fields}
        angle_count: dict[str, int] = {name: 0 for name in model.spec.angle_fields}

        threshold = model.spec.success_threshold
        use_head = bool(model.readout.use_success_head)
        for start in range(0, len(indices), chunk_size):
            idx = indices[start : start + chunk_size]
            fr = torch.from_numpy(val_store.frames[idx]).to(device).unsqueeze(1)  # [N, 1, H, W, 3]
            z = model.encode(fr)[:, 0]
            read = model.read_task(z)

            pred_p = read["progress"].cpu().numpy()
            pred_s = read["success_prob"].cpu().numpy() if "success_prob" in read else None
            true_p = val_store.progress[idx]
            ok_p = np.isfinite(true_p)
            if ok_p.any():
                diff_p = np.abs(pred_p[ok_p] - true_p[ok_p])
                prog_abs_sum += float(diff_p.sum())
                prog_count += int(ok_p.sum())

                hi = ok_p & (true_p >= 0.8)
                if hi.any():
                    high_abs_sum += float(np.abs(pred_p[hi] - true_p[hi]).sum())
                    high_count += int(hi.sum())

                pred_ok = (pred_s[ok_p] > 0.5) if pred_s is not None else (pred_p[ok_p] > threshold)
                true_ok = true_p[ok_p] > threshold
                tp += int(np.sum(pred_ok & true_ok))
                fp += int(np.sum(pred_ok & ~true_ok))
                fn += int(np.sum(~pred_ok & true_ok))
                tn += int(np.sum(~pred_ok & ~true_ok))

            for name in model.spec.label_fields:
                if name not in val_store.labels:
                    continue
                pred_l = read[name].cpu().numpy()
                true_l = val_store.labels[name][idx]
                _, lin_idx, ang_idx = _field_meta(model, name)
                if lin_idx:
                    pl = pred_l[:, list(lin_idx)]
                    tl = true_l[:, list(lin_idx)]
                    ok = np.isfinite(tl)
                    if ok.any():
                        label_err_sum[name] += float(np.abs(pl[ok] - tl[ok]).sum())
                        label_count[name] += int(ok.sum())
                if ang_idx:
                    pa = pred_l[:, list(ang_idx)]
                    ta = true_l[:, list(ang_idx)]
                    ok = np.isfinite(ta)
                    if ok.any():
                        d = pa[ok] - ta[ok]
                        circ = np.abs(np.arctan2(np.sin(d), np.cos(d)))
                        angle_err_sum[name] += float(circ.sum())
                        angle_count[name] += int(ok.sum())

        total_cls = tp + fp + fn + tn
        success_acc = (tp + tn) / total_cls if total_cls > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        return {
            "val_recon_mse": recon_mse,
            "val_recon_psnr": psnr_from_mse(recon_mse),
            "val_1step_mse": one_step_mse,
            "val_1step_psnr": psnr_from_mse(one_step_mse),
            "val_copy_mse": copy_mse,
            "val_copy_psnr": psnr_from_mse(copy_mse),
            "val_1step_vs_copy_ratio": one_step_mse / max(copy_mse, 1e-12),
            "val_1step_better_than_copy": one_step_mse < copy_mse,
            "val_rollout_mse": rollout_mse,
            "val_rollout_psnr": psnr_from_mse(rollout_mse),
            "readout": {
                "n_progress_frames": prog_count,
                "progress_mae": prog_abs_sum / prog_count if prog_count > 0 else None,
                "high_progress_frames": high_count,
                "high_progress_mae": high_abs_sum / high_count if high_count > 0 else None,
                "success_threshold": threshold,
                "success_source": "success_head" if use_head else "progress_threshold",
                "success_agreement": success_acc,
                "success_precision": precision,
                "success_recall": recall,
                "success_f1": f1,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "label_mae": {
                    name: (label_err_sum[name] / label_count[name] if label_count[name] > 0 else None)
                    for name in model.spec.label_fields
                },
                "angle_mae_rad": {
                    name: (angle_err_sum[name] / angle_count[name] if angle_count[name] > 0 else None)
                    for name in model.spec.angle_fields
                },
            },
        }
    finally:
        if was_training:
            model.train()


def _stage_modules(
    model: TrainableWorldModel, stage: int
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Module]]:
    """返回指定阶段需要优化的参数与需要冻结的子模块。"""
    train_mods: list[torch.nn.Module]
    freeze_mods: list[torch.nn.Module]
    if isinstance(model, HybridWorldModel):
        if stage == 1:
            train_mods = [model.state_encoder, model.appearance_encoder, model.renderer, model.readout]
            freeze_mods = [model.dynamics]
        else:
            train_mods = [model.dynamics]
            freeze_mods = [model.state_encoder, model.appearance_encoder, model.renderer, model.readout]
    elif isinstance(model, DiffusionWorldModel):
        if stage == 1:
            train_mods = [model.encoder, model.decoder, model.readout]
            freeze_mods = [model.denoiser]
        else:
            train_mods = [model.denoiser]
            freeze_mods = [model.encoder, model.decoder, model.readout]
    else:
        if stage == 1:
            train_mods = [model.encoder, model.decoder, model.readout]
            freeze_mods = [model.dynamics]
        else:
            train_mods = [model.dynamics]
            freeze_mods = [model.encoder, model.decoder, model.readout]
    params = [p for m in train_mods for p in m.parameters()]
    return params, freeze_mods


def train_worldmodel(
    ws: Workspace,
    cfg: Config,
    name: str,
    *,
    backend: str | None = None,
    resume: str | None = None,
    on_step: StepHook | None = None,
) -> Artifact:
    """训练一个世界模型并登记到注册表（kind="worldmodel"）。支持两阶段解耦、课程展开、EMA 与断点续训。"""
    if resume is not None:
        run_dir = ws.root / "runs" / resume
        if not (run_dir / "checkpoints" / "last.pt").exists():
            raise NotFoundError(f"运行 {resume} 没有可以续训的检查点")
        cfg = load_config(run_dir / "config.toml")
        meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
        name = meta["worldmodel"]
        backend = meta.get("backend", cfg.worldmodel.backend)
    wc = cfg.worldmodel
    resolved_backend = backend or wc.backend
    if resolved_backend not in ("latent", "diffusion", "hybrid"):
        raise NotFoundError(
            f"暂不支持名为 {resolved_backend} 的世界模型训练后端，目前支持：latent、diffusion、hybrid"
        )
    if name == "real":
        raise ConflictError("世界模型不能命名为 real（该名称保留给真实仿真器）")
    if _get_artifact_or_none(ws, name) is not None:
        raise ConflictError(f"名称已被占用：{name}")

    task = get_task(cfg.task.name)
    spec = task.spec
    ds_name = wc.dataset or cfg.data.name
    dataset = load_dataset(ws, spec.name, ds_name)
    train_entries = dataset.entries("train")
    val_entries = dataset.entries("val")
    if not train_entries or not val_entries:
        raise RoboArenaError(f"数据集 {spec.name}/{ds_name} 的训练或验证切分为空")

    train_store = FrameStore.from_dataset_entries(dataset.dir, train_entries)
    val_store = FrameStore.from_dataset_entries(dataset.dir, val_entries)
    label_stats = _extract_label_stats(dataset)
    device = get_device()

    if resolved_backend == "hybrid":
        param_keys = HYBRID_PARAMS
    elif resolved_backend == "diffusion":
        param_keys = DIFFUSION_PARAMS
    else:
        param_keys = LATENT_PARAMS
    model_params: dict[str, Any] = {key: getattr(wc, key) for key in param_keys}

    torch.manual_seed(derive_seed(cfg.seed, f"wm:{name}:init") % (2**31))
    model: TrainableWorldModel
    if resolved_backend == "hybrid":
        model = HybridWorldModel(spec, **model_params, label_stats=label_stats).to(device)
    elif resolved_backend == "diffusion":
        model = DiffusionWorldModel(spec, **model_params, label_stats=label_stats).to(device)
    else:
        model = LatentWorldModel(spec, **model_params, label_stats=label_stats).to(device)

    use_two_stage = bool(wc.two_stage or resolved_backend == "hybrid")
    if use_two_stage:
        s1_steps = wc.stage1_steps if wc.stage1_steps > 0 else max(1, int(round(wc.steps * 0.4)))
        s1_steps = min(s1_steps, max(wc.steps - 1, 1))
    else:
        s1_steps = 0
    s2_steps = max(wc.steps - s1_steps, 1)

    ema = _EMAWeights(model, wc.ema) if wc.ema > 0.0 else None
    rng = make_rng(cfg.seed, f"wm:{name}:batches")
    n_params = sum(p.numel() for p in model.parameters())
    max_ep_len = int(train_store.lengths.max())

    def _make_optimizer(stage: int) -> torch.optim.AdamW:
        if not use_two_stage:
            for p in model.parameters():
                p.requires_grad_(True)
            return torch.optim.AdamW(model.parameters(), lr=wc.lr, weight_decay=wc.weight_decay)
        params, freeze_mods = _stage_modules(model, stage)
        for p in model.parameters():
            p.requires_grad_(True)
        for m in freeze_mods:
            for p in m.parameters():
                p.requires_grad_(False)
        return torch.optim.AdamW(params, lr=wc.lr, weight_decay=wc.weight_decay)

    def _export_state() -> dict[str, Tensor]:
        return ema.cpu_state() if ema is not None else _cpu_state(model)

    def register(run: Run, step: int, artifact_name: str, report: dict[str, Any]) -> Artifact:
        path = run.dir / "checkpoints" / f"step-{step}.pt"
        _save_atomic(_export_state(), path)
        return register_artifact(
            ws,
            task=spec.name,
            name=artifact_name,
            kind="worldmodel",
            backend=resolved_backend,
            checkpoint=path,
            run_id=run.id,
            params={
                **model_params,
                "label_stats": label_stats,
                "dataset": ds_name,
                "dataset_fp": dataset.fingerprint,
                "steps": step,
                "val_1step_mse": round(report["val_1step_mse"], 6),
                "val_copy_mse": round(report["val_copy_mse"], 6),
                "val_progress_mae": (
                    round(report["readout"]["progress_mae"], 5)
                    if report["readout"]["progress_mae"] is not None
                    else None
                ),
            },
        )

    def run_val(run: Run, step: int, *, full_readout: bool) -> dict[str, Any]:
        if ema is not None:
            with ema.applied(model):
                report = evaluate_worldmodel_val(
                    model, val_store, wc, device, cfg.seed, full_readout=full_readout
                )
        else:
            report = evaluate_worldmodel_val(
                model, val_store, wc, device, cfg.seed, full_readout=full_readout
            )
        run.log_metric(step, "val_recon_mse", report["val_recon_mse"])
        run.log_metric(step, "val_1step_mse", report["val_1step_mse"])
        run.log_metric(step, "val_copy_mse", report["val_copy_mse"])
        run.log_metric(step, "val_1step_psnr", report["val_1step_psnr"])
        run.log_metric(step, "val_rollout_mse", report["val_rollout_mse"])
        if report["readout"]["progress_mae"] is not None:
            run.log_metric(step, "val_progress_mae", report["readout"]["progress_mae"])
        run.log_metric(step, "val_success_agreement", report["readout"]["success_agreement"])
        return report

    def loop(
        run: Run,
        step: int,
        optimizer: torch.optim.AdamW,
        active_stage: int,
    ) -> Artifact:
        ckpt_dir = run.dir / "checkpoints"
        ckpt_dir.mkdir(exist_ok=True)
        started, started_step = time.perf_counter(), step
        last_report: dict[str, Any] | None = None
        model.train()

        # 阶段二预编码缓存（进入阶段二时按需构建）
        cached_z: np.ndarray | None = None
        cached_states: np.ndarray | None = None
        cached_ep_app: np.ndarray | None = None
        valid_ep_mask: np.ndarray | None = None

        def _prepare_stage2_cache() -> None:
            nonlocal cached_z, cached_states, cached_ep_app, valid_ep_mask
            if isinstance(model, HybridWorldModel):
                if cached_states is None:
                    cached_states, cached_ep_app, valid_ep_mask = _preencode_hybrid_store(
                        model, train_store, device, pseudo_label_unlabeled=wc.pseudo_label_unlabeled
                    )
                    log.info(
                        "hybrid 阶段二预编码完成",
                        extra={
                            "worldmodel": name,
                            "valid_episodes": int(valid_ep_mask.sum()),
                            "total_episodes": train_store.n_episodes,
                        },
                    )
            else:
                if cached_z is None:
                    cached_z = _preencode_latent_store(model, train_store, device)
                    log.info(
                        "隐空间阶段二预编码完成",
                        extra={"worldmodel": name, "shape": list(cached_z.shape)},
                    )

        if use_two_stage and active_stage == 2:
            _prepare_stage2_cache()

        while step < wc.steps:
            # 阶段一完成，切换至阶段二（将 EMA 权重同步到主权重以稳固冻结表征）
            if use_two_stage and active_stage == 1 and step >= s1_steps:
                if ema is not None:
                    model.load_state_dict(ema.shadow)
                active_stage = 2
                optimizer = _make_optimizer(2)
                _prepare_stage2_cache()

            if use_two_stage:
                if active_stage == 1:
                    stage_step, stage_total = step, s1_steps
                    stage_warmup = min(wc.warmup, max(s1_steps // 10, 1))
                else:
                    stage_step, stage_total = step - s1_steps, s2_steps
                    stage_warmup = min(wc.warmup, max(s2_steps // 10, 1))
                cur_lr = _lr_at(stage_step, wc.lr, stage_warmup, stage_total)
            else:
                stage_step, stage_total = step, wc.steps
                cur_lr = _lr_at(step, wc.lr, wc.warmup, wc.steps)

            for group in optimizer.param_groups:
                group["lr"] = cur_lr

            if use_two_stage and active_stage == 1:
                if isinstance(model, HybridWorldModel):
                    losses = _stage1_hybrid_step(model, train_store, wc, device, rng)
                else:
                    losses = _stage1_latent_step(model, train_store, wc, device, rng)
            elif use_two_stage and active_stage == 2:
                h_cur = _curriculum_horizon(
                    wc.rollout_schedule, wc.rollout_steps, stage_step, stage_total, max_ep_len
                )
                ss_cur = _ss_prob(wc.scheduled_sampling_max, stage_step, stage_total)
                if isinstance(model, HybridWorldModel):
                    assert (
                        cached_states is not None and cached_ep_app is not None and valid_ep_mask is not None
                    )
                    losses = _stage2_hybrid_step(
                        model,
                        train_store,
                        cached_states,
                        cached_ep_app,
                        valid_ep_mask,
                        wc,
                        device,
                        rng,
                        h_steps=h_cur,
                        ss_prob=ss_cur,
                    )
                else:
                    assert cached_z is not None
                    losses = _stage2_latent_step(
                        model,
                        train_store,
                        cached_z,
                        wc,
                        device,
                        rng,
                        h_steps=h_cur,
                        ss_prob=ss_cur,
                    )
            else:
                h_cur = _curriculum_horizon(
                    wc.rollout_schedule, wc.rollout_steps, stage_step, stage_total, max_ep_len
                )
                ss_cur = _ss_prob(wc.scheduled_sampling_max, stage_step, stage_total)
                batch = train_store.worldmodel_batch(
                    rng,
                    wc.batch,
                    wc.context_frames,
                    h_cur,
                    high_progress_prob=wc.high_progress_prob,
                )
                losses = compute_batch_losses(model, batch, wc, device, rng=rng, ss_prob=ss_cur)

            optimizer.zero_grad(set_to_none=True)
            losses["loss"].backward()
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            torch.nn.utils.clip_grad_norm_(trainable_params, wc.grad_clip)
            optimizer.step()
            if ema is not None:
                ema.update(model)
            step += 1

            if step % wc.log_every == 0 or step == wc.steps:
                run.log_metric(step, "loss", float(losses["loss"].item()))
                run.log_metric(step, "recon_loss", float(losses["recon_loss"].item()))
                run.log_metric(step, "latent_loss", float(losses["latent_loss"].item()))
                run.log_metric(step, "pixel_loss", float(losses["pixel_loss"].item()))
                run.log_metric(step, "readout_loss", float(losses["readout_loss"].item()))

            need_eval = step % wc.eval_every == 0 or step == wc.steps
            need_snap = step in wc.snapshots and step != wc.steps
            if need_eval or need_snap:
                last_report = run_val(run, step, full_readout=(step == wc.steps or need_snap))
                elapsed = max(time.perf_counter() - started, 1e-6)
                run.log_metric(step, "steps_per_sec", (step - started_step) / elapsed)
                if need_eval:
                    state: dict[str, Any] = {
                        "model": _cpu_state(model),
                        "optimizer": optimizer.state_dict(),
                        "step": step,
                        "stage": active_stage,
                        "rng": json.dumps(rng.bit_generator.state),
                    }
                    if ema is not None:
                        state["ema"] = ema.cpu_state()
                    _save_atomic(state, ckpt_dir / "last.pt")
                if need_snap and _get_artifact_or_none(ws, f"{name}-step{step}") is None:
                    register(run, step, f"{name}-step{step}", last_report)
                log.info(
                    "世界模型验证",
                    extra={
                        "worldmodel": name,
                        "step": step,
                        "stage": active_stage,
                        "val_1step_mse": round(last_report["val_1step_mse"], 6),
                        "val_copy_mse": round(last_report["val_copy_mse"], 6),
                        "val_progress_mae": (
                            round(last_report["readout"]["progress_mae"], 4)
                            if last_report["readout"]["progress_mae"] is not None
                            else None
                        ),
                    },
                )
            if on_step is not None:
                on_step(step)

        if last_report is None:
            last_report = run_val(run, step, full_readout=True)
        (run.dir / "val_report.json").write_text(
            json.dumps(last_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        run.update_meta(val_report=last_report)
        artifact = register(run, step, name, last_report)
        log.info(
            "世界模型训练完成",
            extra={
                "worldmodel": name,
                "backend": resolved_backend,
                "steps": step,
                "params": n_params,
                "val_1step_mse": round(last_report["val_1step_mse"], 6),
                "val_copy_mse": round(last_report["val_copy_mse"], 6),
            },
        )
        return artifact

    if resume is None:
        init_stage = 1 if use_two_stage else 0
        optimizer = _make_optimizer(init_stage)
        with start_run(
            ws,
            "train_wm",
            config=cfg.to_dict(),
            config_toml=cfg.to_toml(),
            seed=cfg.seed,
            dataset_fp=dataset.fingerprint,
            device=str(device),
        ) as run:
            run.update_meta(
                worldmodel=name,
                backend=resolved_backend,
                two_stage=use_two_stage,
                stage1_steps=s1_steps,
                dataset=f"{spec.name}/{ds_name}",
                n_params=n_params,
                train_episodes=train_store.n_episodes,
                val_episodes=val_store.n_episodes,
            )
            return loop(run, 0, optimizer, init_stage)

    with resume_run(ws, resume) as run:
        state = torch.load(run.dir / "checkpoints" / "last.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        saved_stage = int(state.get("stage", 1 if use_two_stage else 0))
        optimizer = _make_optimizer(saved_stage)
        optimizer.load_state_dict(state["optimizer"])
        if ema is not None and "ema" in state:
            ema.load_state(state["ema"], device)
        rng.bit_generator.state = json.loads(state["rng"])
        truncate_metrics(run.dir, int(state["step"]))
        return loop(run, int(state["step"]), optimizer, saved_stage)
