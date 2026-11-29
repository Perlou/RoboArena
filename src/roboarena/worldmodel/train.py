"""世界模型训练循环（FR-W1、FR-W2、FR-M3）：联合训练卷积自编码器、隐空间动力学与任务判定头。

特点：
- 预测损失用全部回合（含无位姿标签的人类演示）；判定头损失仅在有真值（非 NaN）的帧上计算。
- 多步自回归展开损失缓解长视野漂移；高进度片段按配置比例过采样缓解成功帧稀少。
- 每次验证同时报告：
  1. 一步预测误差 vs「复制上一帧」基线（FR-W1）；
  2. 真实画面验证集全量帧上的进度 MAE、成功判定一致率与各标签误差（FR-W2）。
- 全部训练随机性由同一个 NumPy 发生器驱动，CPU 上中断后续训与不中断训练逐位一致（FR-M3）。
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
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
from roboarena.worldmodel.latent import LATENT_PARAMS, LatentWorldModel, psnr_from_mse

TrainableWorldModel = LatentWorldModel | DiffusionWorldModel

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


def _readout_loss(
    model: TrainableWorldModel,
    z_flat: Tensor,
    progress_flat: Tensor,
    labels_flat: dict[str, Tensor],
) -> Tensor:
    raw = model.read_raw(z_flat)
    total = z_flat.new_zeros(())

    valid_p = torch.isfinite(progress_flat)
    if valid_p.any():
        target_p = progress_flat[valid_p].clamp(0.0, 1.0)
        pred_p = raw["progress"][valid_p]
        err = F.smooth_l1_loss(pred_p, target_p, beta=0.05, reduction="none")
        # 高进度帧更稀少且直接影响成功判定，给适度更高权重（基于任务无关的 progress 信号）
        weight = torch.where(target_p >= 0.85, 2.0, 1.0)
        total = total + (err * weight).sum() / weight.sum()

        # 若启用独立二分类成功判定头，使用正样本加权 BCE 缓解成功帧极度稀疏问题（v0.4）
        if "success_logit" in raw:
            target_ok = (target_p > model.spec.success_threshold).float()
            pos_w = target_ok.new_tensor(20.0)
            bce = F.binary_cross_entropy_with_logits(
                raw["success_logit"][valid_p], target_ok, pos_weight=pos_w
            )
            total = total + 0.25 * bce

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
    """带运动显著性加权的像素 MSE：提高相邻帧发生变化的前景区域权重，不把稀疏前景抹成纯背景。"""
    changed = (target - prev).abs().amax(dim=-3, keepdim=True) > 0.02
    weight = 1.0 + motion_boost * changed.float()
    return (((pred - target) ** 2) * weight).mean()


def compute_batch_losses(
    model: TrainableWorldModel,
    batch: WorldModelBatch,
    wc: WorldModelConfig,
    device: torch.device,
    *,
    rng: np.random.Generator | None = None,
) -> dict[str, Tensor]:
    """计算一个序列批的自编码重建、隐空间多步预测、解码像素预测与任务判定头损失。"""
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
    # 截断 z_true 梯度避免编码器作弊；解码 z_pred 时冻结解码器参数（仅把像素梯度传回 dynamics），
    # 防止训练初期不准的 z_pred 反向污染解码器、把运动前景拉糊。
    z_detached = z_true.detach()
    z_win = z_detached[:, :k]
    noise_rng = rng if rng is not None else make_rng(0, "wm:step_noise")
    if wc.latent_noise_std > 0.0:
        eps_np = noise_rng.standard_normal(size=tuple(z_win.shape)).astype(np.float32) * wc.latent_noise_std
        z_win = z_win + torch.from_numpy(eps_np).to(device=device, dtype=z_win.dtype)

    latent_loss = z_true.new_zeros(())
    pixel_loss = z_true.new_zeros(())
    z_preds: list[Tensor] = []

    dec_params = tuple(model.decoder.parameters())
    prev_grad = [p.requires_grad for p in dec_params]
    for p in dec_params:
        p.requires_grad_(False)
    try:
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
            z_win = torch.cat([z_win[:, 1:], z_pred.unsqueeze(1)], dim=1)
    finally:
        for p, g in zip(dec_params, prev_grad, strict=True):
            p.requires_grad_(g)

    latent_loss = latent_loss / h_steps
    pixel_loss = pixel_loss / h_steps

    # 3) 任务判定头损失：截断隐状态梯度，避免尺度更大的判定头损失淹没自编码器的像素重建梯度
    readout_real = _readout_loss(
        model,
        z_detached.reshape(b * seq_len, c, gh, gw),
        progress_t.reshape(b * seq_len),
        {name: val.reshape(b * seq_len, -1) for name, val in labels_t.items()},
    )
    z_pred_stack = torch.stack(z_preds, dim=1).detach()  # [B, H, C, h, w]
    readout_pred = _readout_loss(
        model,
        z_pred_stack.reshape(b * h_steps, c, gh, gw),
        progress_t[:, k:].reshape(b * h_steps),
        {name: val[:, k:].reshape(b * h_steps, -1) for name, val in labels_t.items()},
    )
    readout_loss = readout_real + 0.1 * readout_pred

    # 像素 MSE 数值量级在 1e-3~1e-2，乘以 10 与隐空间损失（1e-2~1e-1）量级匹配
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
        h_steps = wc.rollout_steps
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
            _, _, c, gh, gw = z_true.shape
            recon_f = (
                model.decode_float(z_true.reshape(b * seq_len, c, gh, gw))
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
                _, lin_idx, ang_idx = model.readout.field_meta(name)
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
                        # 周期性角度误差折回 (-π, π]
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


def train_worldmodel(
    ws: Workspace,
    cfg: Config,
    name: str,
    *,
    backend: str | None = None,
    resume: str | None = None,
    on_step: StepHook | None = None,
) -> Artifact:
    """训练一个世界模型并登记到注册表（kind="worldmodel"）。支持断点续训与训练中途快照。"""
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
    if resolved_backend not in ("latent", "diffusion"):
        raise NotFoundError(
            f"暂不支持名为 {resolved_backend} 的世界模型训练后端，目前支持：latent、diffusion"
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
    param_keys = DIFFUSION_PARAMS if resolved_backend == "diffusion" else LATENT_PARAMS
    model_params: dict[str, Any] = {key: getattr(wc, key) for key in param_keys}

    torch.manual_seed(derive_seed(cfg.seed, f"wm:{name}:init") % (2**31))
    model: TrainableWorldModel
    if resolved_backend == "diffusion":
        model = DiffusionWorldModel(spec, **model_params, label_stats=label_stats).to(device)
    else:
        model = LatentWorldModel(spec, **model_params, label_stats=label_stats).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=wc.lr, weight_decay=wc.weight_decay)
    rng = make_rng(cfg.seed, f"wm:{name}:batches")
    n_params = sum(p.numel() for p in model.parameters())

    def register(run: Run, step: int, artifact_name: str, report: dict[str, Any]) -> Artifact:
        path = run.dir / "checkpoints" / f"step-{step}.pt"
        _save_atomic(_cpu_state(model), path)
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
        report = evaluate_worldmodel_val(model, val_store, wc, device, cfg.seed, full_readout=full_readout)
        run.log_metric(step, "val_recon_mse", report["val_recon_mse"])
        run.log_metric(step, "val_1step_mse", report["val_1step_mse"])
        run.log_metric(step, "val_copy_mse", report["val_copy_mse"])
        run.log_metric(step, "val_1step_psnr", report["val_1step_psnr"])
        run.log_metric(step, "val_rollout_mse", report["val_rollout_mse"])
        if report["readout"]["progress_mae"] is not None:
            run.log_metric(step, "val_progress_mae", report["readout"]["progress_mae"])
        run.log_metric(step, "val_success_agreement", report["readout"]["success_agreement"])
        return report

    def loop(run: Run, step: int) -> Artifact:
        ckpt_dir = run.dir / "checkpoints"
        ckpt_dir.mkdir(exist_ok=True)
        started, started_step = time.perf_counter(), step
        last_report: dict[str, Any] | None = None
        model.train()

        while step < wc.steps:
            batch = train_store.worldmodel_batch(
                rng,
                wc.batch,
                wc.context_frames,
                wc.rollout_steps,
                high_progress_prob=wc.high_progress_prob,
            )
            for group in optimizer.param_groups:
                group["lr"] = _lr_at(step, wc.lr, wc.warmup, wc.steps)

            losses = compute_batch_losses(model, batch, wc, device, rng=rng)
            optimizer.zero_grad(set_to_none=True)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), wc.grad_clip)
            optimizer.step()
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
                    state = {
                        "model": _cpu_state(model),
                        "optimizer": optimizer.state_dict(),
                        "step": step,
                        "rng": json.dumps(rng.bit_generator.state),
                    }
                    _save_atomic(state, ckpt_dir / "last.pt")
                if need_snap and _get_artifact_or_none(ws, f"{name}-step{step}") is None:
                    register(run, step, f"{name}-step{step}", last_report)
                log.info(
                    "世界模型验证",
                    extra={
                        "worldmodel": name,
                        "step": step,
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
                dataset=f"{spec.name}/{ds_name}",
                n_params=n_params,
                train_episodes=train_store.n_episodes,
                val_episodes=val_store.n_episodes,
            )
            return loop(run, 0)

    with resume_run(ws, resume) as run:
        state = torch.load(run.dir / "checkpoints" / "last.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = json.loads(state["rng"])
        truncate_metrics(run.dir, int(state["step"]))
        return loop(run, int(state["step"]))
