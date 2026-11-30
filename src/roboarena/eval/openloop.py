"""开环误差诊断与可信视野（FR-E4、docs/PLAN.md 第 2.2 节），以及验证集阈值校准（M6 消融）。

从验证集回合的真实第 0 帧出发，喂入真实动作序列，自回归展开 H 步：
逐步骤比较神经仿真器预测画面与真实画面、静止基线（复制第 0 帧）、单步基线（复制上一帧），
并计算开环读出进度 MAE 与预注册阈值下的可信视野。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from roboarena.config import Config
from roboarena.core.device import get_device
from roboarena.core.errors import RoboArenaError
from roboarena.data.dataset import load_dataset
from roboarena.data.episodes import load_episode
from roboarena.store.registry import checkpoint_path, get_artifact
from roboarena.store.workspace import Workspace
from roboarena.tasks import get_task
from roboarena.worldmodel import build_worldmodel


def _psnr_from_mse(mse: float) -> float:
    return 120.0 if mse <= 1e-12 else float(-10.0 * math.log10(mse))


DEFAULT_PIXEL_THRESHOLD = 0.005  # 对应 PSNR 23.0 dB（PLAN.md 2.2 预注册）
DEFAULT_PROGRESS_THRESHOLD = 0.10  # 进度 MAE 上限（PLAN.md 2.2 预注册）


@dataclass(frozen=True)
class OpenLoopPoint:
    step: int
    mse: float
    psnr: float
    copy_init_mse: float
    copy_init_psnr: float
    copy_prev_mse: float
    progress_mae: float | None
    cycle_drift: float | None = None  # 无监督循环一致性漂移分 RMSE(z_pred, encode(decode(z_pred)))（v0.5）
    state_mae: float | None = None  # 归一化状态标签平均误差（v0.5）

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "mse": round(self.mse, 6),
            "psnr": round(self.psnr, 3),
            "copy_init_mse": round(self.copy_init_mse, 6),
            "copy_init_psnr": round(self.copy_init_psnr, 3),
            "copy_prev_mse": round(self.copy_prev_mse, 6),
            "progress_mae": round(self.progress_mae, 5) if self.progress_mae is not None else None,
            "cycle_drift": round(self.cycle_drift, 5) if self.cycle_drift is not None else None,
            "state_mae": round(self.state_mae, 5) if self.state_mae is not None else None,
        }


@dataclass(frozen=True)
class OpenLoopReport:
    task: str
    worldmodel: str
    dataset: str
    dataset_fp: str
    split: str
    n_episodes: int
    horizon: int
    pixel_threshold: float
    progress_threshold: float
    trusted_horizon_pixel: int
    trusted_horizon_progress: int
    trusted_horizon: int
    curve: tuple[OpenLoopPoint, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "worldmodel": self.worldmodel,
            "dataset": self.dataset,
            "dataset_fp": self.dataset_fp,
            "split": self.split,
            "n_episodes": self.n_episodes,
            "horizon": self.horizon,
            "pixel_threshold": self.pixel_threshold,
            "progress_threshold": self.progress_threshold,
            "trusted_horizon_pixel": self.trusted_horizon_pixel,
            "trusted_horizon_progress": self.trusted_horizon_progress,
            "trusted_horizon": self.trusted_horizon,
            "curve": [p.to_dict() for p in self.curve],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OpenLoopReport:
        return cls(
            task=str(data["task"]),
            worldmodel=str(data["worldmodel"]),
            dataset=str(data["dataset"]),
            dataset_fp=str(data["dataset_fp"]),
            split=str(data["split"]),
            n_episodes=int(data["n_episodes"]),
            horizon=int(data["horizon"]),
            pixel_threshold=float(data["pixel_threshold"]),
            progress_threshold=float(data["progress_threshold"]),
            trusted_horizon_pixel=int(data["trusted_horizon_pixel"]),
            trusted_horizon_progress=int(data["trusted_horizon_progress"]),
            trusted_horizon=int(data["trusted_horizon"]),
            curve=tuple(
                OpenLoopPoint(
                    step=int(p["step"]),
                    mse=float(p["mse"]),
                    psnr=float(p["psnr"]),
                    copy_init_mse=float(p["copy_init_mse"]),
                    copy_init_psnr=float(p["copy_init_psnr"]),
                    copy_prev_mse=float(p["copy_prev_mse"]),
                    progress_mae=float(p["progress_mae"]) if p["progress_mae"] is not None else None,
                    cycle_drift=float(p["cycle_drift"]) if p.get("cycle_drift") is not None else None,
                    state_mae=float(p["state_mae"]) if p.get("state_mae") is not None else None,
                )
                for p in data["curve"]
            ),
        )


def _trusted_horizon(values: list[float | None], threshold: float) -> int:
    """误差首次超过 threshold 之前的最大连续步数。"""
    ok = 0
    for v in values:
        if v is None:
            ok += 1
            continue
        if v > threshold:
            break
        ok += 1
    return ok


def _cache_path(
    ws: Workspace, wm_name: str, wm_sha: str, ds_fp: str, split: str, horizon: int, n_episodes: int
) -> Path:
    return (
        ws.root
        / "reports"
        / "openloop"
        / f"{wm_name}-{wm_sha[:8]}-{ds_fp[:8]}-{split}-h{horizon}-n{n_episodes}.json"
    )


def run_openloop(
    ws: Workspace,
    cfg: Config,
    worldmodel_name: str,
    *,
    dataset_name: str | None = None,
    split: str = "val",
    n_episodes: int = 32,
    horizon: int = 50,
    pixel_threshold: float = DEFAULT_PIXEL_THRESHOLD,
    progress_threshold: float = DEFAULT_PROGRESS_THRESHOLD,
    force: bool = False,
) -> OpenLoopReport:
    """在数据集指定切分上跑多步开环展开诊断，结果按指纹缓存。"""
    if horizon <= 0 or n_episodes <= 0:
        raise RoboArenaError("horizon 与 n_episodes 都必须大于 0")
    task = get_task(cfg.task.name)
    spec = task.spec
    wm = get_artifact(ws, worldmodel_name, kind="worldmodel")
    if wm.task != spec.name:
        raise RoboArenaError(f"世界模型 {worldmodel_name} 属于任务 {wm.task}，当前任务是 {spec.name}")

    ds_name = dataset_name or str(wm.params.get("dataset") or cfg.worldmodel.dataset or cfg.data.name)
    dataset = load_dataset(ws, spec.name, ds_name)

    entries = [e for e in dataset.entries(split) if int(e["length"]) >= horizon]
    if not entries:
        # 冒烟配置里回合可能较短（如 12 步），自动截短到最长可用回合长度
        all_entries = dataset.entries(split)
        if not all_entries:
            raise RoboArenaError(f"数据集 {spec.name}/{ds_name} 的 {split} 切分为空")
        horizon = max(1, min(horizon, max(int(e["length"]) for e in all_entries)))
        entries = [e for e in all_entries if int(e["length"]) >= horizon]

    # 优先选带完整标签的回合；等间隔确定性抽取，覆盖各种来源
    labeled = [e for e in entries if e.get("labeled")]
    pool = labeled if len(labeled) >= min(n_episodes, len(entries)) else entries
    take = min(n_episodes, len(pool))
    step_stride = max(1, len(pool) // take)
    chosen = pool[::step_stride][:take]

    cache = _cache_path(ws, wm.name, wm.sha256, dataset.fingerprint, split, horizon, len(chosen))
    if cache.exists() and not force:
        cached = OpenLoopReport.from_dict(json.loads(cache.read_text(encoding="utf-8")))
        if cached.pixel_threshold == pixel_threshold and cached.progress_threshold == progress_threshold:
            return cached

    episodes = [load_episode(dataset.dir / e["file"]) for e in chosen]
    device = get_device()
    model = build_worldmodel(wm.backend, spec, wm.params, checkpoint_path(ws, wm), device=device)
    k_ctx = model.context_frames
    b = len(episodes)

    # 组装批量张量：[B, H+1, H_img, W_img, 3]、[B, H, A]、[B, H+1]
    true_frames = np.stack([ep.frames[: horizon + 1] for ep in episodes])  # uint8
    true_actions = np.stack([ep.actions[:horizon] for ep in episodes]).astype(np.float32)
    true_progress = np.stack([ep.progress[: horizon + 1] for ep in episodes]).astype(np.float32)
    true_labels = {
        name: np.stack([ep.labels[name][: horizon + 1] for ep in episodes]).astype(np.float32)
        for name in spec.label_fields
        if all(name in ep.labels for ep in episodes)
    }
    label_stats = dataset.manifest.get("stats", {})
    true_f = true_frames.astype(np.float32) / 255.0

    curve: list[OpenLoopPoint] = []
    with torch.inference_mode():
        f0 = torch.from_numpy(true_frames[:, 0:1]).to(device)  # [B, 1, H, W, 3]
        z0 = model.encode(f0)  # [B, 1, *Z]
        repeat_dims = (1, k_ctx, *(1 for _ in range(z0.ndim - 2)))
        z_win = z0.repeat(*repeat_dims)
        a_win: torch.Tensor | None = None

        for t in range(horizon):
            a_t = torch.from_numpy(true_actions[:, t]).to(device)  # [B, A]
            if a_win is None:
                a_win = a_t.unsqueeze(1).repeat(1, k_ctx, 1)
            else:
                a_win = torch.cat([a_win[:, 1:], a_t.unsqueeze(1)], dim=1)

            next_z = model.predict(z_win, a_win)
            z_win = torch.cat([z_win[:, 1:], next_z.unsqueeze(1)], dim=1)

            pred_t = model.decode(next_z)  # [B, H, W, 3] uint8
            re_z = model.encode(pred_t.unsqueeze(1))[:, 0]
            reduce_dims = tuple(range(1, next_z.ndim))
            cycle_drift = float(torch.sqrt(torch.mean((next_z - re_z) ** 2, dim=reduce_dims)).mean().item())

            pred_u8 = pred_t.cpu().numpy()
            pred_f = pred_u8.astype(np.float32) / 255.0
            gt_f = true_f[:, t + 1]

            mse = float(np.mean((pred_f - gt_f) ** 2))
            copy_init_mse = float(np.mean((true_f[:, 0] - gt_f) ** 2))
            copy_prev_mse = float(np.mean((true_f[:, t] - gt_f) ** 2))

            read = model.read_task(next_z)
            pred_p = read["progress"].clamp(0.0, 1.0).cpu().numpy()
            gt_p = true_progress[:, t + 1]
            ok_p = np.isfinite(gt_p)
            prog_mae = float(np.mean(np.abs(pred_p[ok_p] - gt_p[ok_p]))) if ok_p.any() else None

            # 计算归一化状态标签综合 MAE（线性维按训练集 std 归一，角度维用圆周弧度误差）
            state_errs: list[float] = []
            for name, gt_arr in true_labels.items():
                if name not in read:
                    continue
                pred_l = read[name].cpu().numpy()
                gt_l = gt_arr[:, t + 1]
                ang_set = set(spec.angle_fields.get(name, ()))
                stat = label_stats.get(f"labels.{name}", {})
                stds = stat.get("std") if isinstance(stat, dict) else None
                for col in range(gt_l.shape[1]):
                    ok_c = np.isfinite(gt_l[:, col])
                    if not ok_c.any():
                        continue
                    if col in ang_set:
                        d = pred_l[ok_c, col] - gt_l[ok_c, col]
                        err = float(np.mean(np.abs(np.arctan2(np.sin(d), np.cos(d)))))
                    else:
                        scale = max(float(stds[col]), 1e-3) if stds and col < len(stds) else 1.0
                        err = float(np.mean(np.abs(pred_l[ok_c, col] - gt_l[ok_c, col]) / scale))
                    state_errs.append(err)
            state_mae = float(np.mean(state_errs)) if state_errs else None

            curve.append(
                OpenLoopPoint(
                    step=t + 1,
                    mse=mse,
                    psnr=_psnr_from_mse(mse),
                    copy_init_mse=copy_init_mse,
                    copy_init_psnr=_psnr_from_mse(copy_init_mse),
                    copy_prev_mse=copy_prev_mse,
                    progress_mae=prog_mae,
                    cycle_drift=cycle_drift,
                    state_mae=state_mae,
                )
            )

    th_px = _trusted_horizon([p.mse for p in curve], pixel_threshold)
    th_pr = _trusted_horizon([p.progress_mae for p in curve], progress_threshold)
    report = OpenLoopReport(
        task=spec.name,
        worldmodel=wm.name,
        dataset=ds_name,
        dataset_fp=dataset.fingerprint,
        split=split,
        n_episodes=b,
        horizon=horizon,
        pixel_threshold=pixel_threshold,
        progress_threshold=progress_threshold,
        trusted_horizon_pixel=th_px,
        trusted_horizon_progress=th_pr,
        trusted_horizon=min(th_px, th_pr),
        curve=tuple(curve),
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def calibrate_progress_threshold(
    ws: Workspace,
    cfg: Config,
    worldmodel_name: str,
    *,
    dataset_name: str | None = None,
    split: str = "val",
) -> dict[str, Any]:
    """仅在验证集真实画面上搜索最大化成功 F1 的进度阈值 τ*（用于 M6 判定方式消融，绝不接触评测集）。"""
    task = get_task(cfg.task.name)
    spec = task.spec
    wm = get_artifact(ws, worldmodel_name, kind="worldmodel")
    ds_name = dataset_name or str(wm.params.get("dataset") or cfg.worldmodel.dataset or cfg.data.name)
    dataset = load_dataset(ws, spec.name, ds_name)
    device = get_device()
    model = build_worldmodel(wm.backend, spec, wm.params, checkpoint_path(ws, wm), device=device)

    preds: list[np.ndarray] = []
    trues: list[np.ndarray] = []
    with torch.inference_mode():
        for entry in dataset.entries(split):
            ep = load_episode(dataset.dir / entry["file"])
            ok = np.isfinite(ep.progress)
            if not ok.any():
                continue
            frames = ep.frames[ok]
            for start in range(0, len(frames), 128):
                fr = torch.from_numpy(frames[start : start + 128]).to(device).unsqueeze(1)
                z = model.encode(fr)[:, 0]
                preds.append(model.read_task(z)["progress"].clamp(0.0, 1.0).cpu().numpy())
            trues.append(ep.progress[ok])

    if not preds:
        raise RoboArenaError(f"数据集 {spec.name}/{ds_name} 的 {split} 切分没有带进度标签的帧")
    pred_all = np.concatenate(preds)
    true_all = np.concatenate(trues)
    gt_ok = true_all > spec.success_threshold

    best_tau = spec.success_threshold
    best_f1 = -1.0
    best_stats: dict[str, Any] = {}
    for tau in np.linspace(0.50, 0.98, 97):
        pr_ok = pred_all > float(tau)
        tp = int(np.sum(pr_ok & gt_ok))
        fp = int(np.sum(pr_ok & ~gt_ok))
        fn = int(np.sum(~pr_ok & gt_ok))
        tn = int(np.sum(~pr_ok & ~gt_ok))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_tau = float(tau)
            best_stats = {
                "threshold": round(best_tau, 4),
                "f1": round(f1, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "agreement": round((tp + tn) / len(gt_ok), 5),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
            }
    return best_stats
