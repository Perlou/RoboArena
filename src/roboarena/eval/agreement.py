"""排序一致性分析（FR-E3、FR-E5、docs/PLAN.md 第 2.1/2.3 节）。

由数据库里的逐回合记录现算，同时在「成功率」和「平均最大进度」两套口径上报告：
Spearman 秩相关、策略级与初始状态级 95% bootstrap 置信区间、MMRV、偏差与 MAE。
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from roboarena.config import Config
from roboarena.core.errors import NotFoundError, RoboArenaError
from roboarena.eval.stats import (
    bias_and_mae,
    bootstrap_spearman,
    bootstrap_spearman_by_init,
    mmrv,
    spearman_rho,
    wilson_interval,
)
from roboarena.sim import REAL
from roboarena.store import evals as eval_store
from roboarena.store.registry import get_artifact, list_artifacts
from roboarena.store.suites import load_suite
from roboarena.store.workspace import Workspace
from roboarena.tasks import get_task


def _clean_float(x: float) -> float | None:
    return None if math.isnan(x) or math.isinf(x) else round(float(x), 6)


@dataclass(frozen=True)
class PolicyPoint:
    policy: str
    n_real: int
    real_rate: float
    real_ci_low: float
    real_ci_high: float
    real_max_progress: float
    n_sim: int
    sim_rate: float
    sim_ci_low: float
    sim_ci_high: float
    sim_max_progress: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "n_real": self.n_real,
            "real_rate": round(self.real_rate, 6),
            "real_ci_low": round(self.real_ci_low, 6),
            "real_ci_high": round(self.real_ci_high, 6),
            "real_max_progress": round(self.real_max_progress, 6),
            "n_sim": self.n_sim,
            "sim_rate": round(self.sim_rate, 6),
            "sim_ci_low": round(self.sim_ci_low, 6),
            "sim_ci_high": round(self.sim_ci_high, 6),
            "sim_max_progress": round(self.sim_max_progress, 6),
        }


@dataclass(frozen=True)
class MetricAgreement:
    spearman_rho: float | None
    ci_policy: tuple[float | None, float | None]
    ci_init: tuple[float | None, float | None]
    mmrv: float | None
    bias: float | None
    mae: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "spearman_rho": self.spearman_rho,
            "ci_policy": list(self.ci_policy),
            "ci_init": list(self.ci_init),
            "mmrv": self.mmrv,
            "bias": self.bias,
            "mae": self.mae,
        }


@dataclass(frozen=True)
class AgreementReport:
    task: str
    suite: str
    worldmodel: str
    n_policies: int
    max_steps: int | None
    sim_progress_threshold: float | None
    success_rate: MetricAgreement
    max_progress: MetricAgreement
    points: tuple[PolicyPoint, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "suite": self.suite,
            "worldmodel": self.worldmodel,
            "n_policies": self.n_policies,
            "max_steps": self.max_steps,
            "sim_progress_threshold": self.sim_progress_threshold,
            "success_rate": self.success_rate.to_dict(),
            "max_progress": self.max_progress.to_dict(),
            "points": [p.to_dict() for p in self.points],
        }


def _collect_episodes_by_policy(
    ws: Workspace,
    suite_id: int,
    sim: str,
    *,
    max_steps: int | None,
) -> dict[str, list[tuple[int, int, float]]]:
    """返回 {策略名: [(init_index, success, max_progress), ...]}。"""
    grouped: dict[str, list[tuple[int, int, float]]] = {}
    for ev in eval_store.done_evals(ws, suite_id, sim):
        if max_steps is not None and int(ev["max_steps"]) != max_steps:
            continue
        rows = eval_store.episodes_of(ws, ev["id"])
        grouped.setdefault(ev["policy"], []).extend(
            (int(r["init_index"]), int(r["success"]), float(r["max_progress"])) for r in rows
        )
    return grouped


def _paired_init_matrices(
    policies: Sequence[str],
    real_map: dict[str, list[tuple[int, int, float]]],
    sim_map: dict[str, list[tuple[int, int, float]]],
    *,
    sim_progress_threshold: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """若所有策略在两边共享相同的初始状态集合，构造 [M, N_inits] 配对矩阵供按初始状态 bootstrap。"""
    common_inits: set[int] | None = None
    for p in policies:
        r_idx = {idx for idx, _, _ in real_map[p]}
        s_idx = {idx for idx, _, _ in sim_map[p]}
        both = r_idx & s_idx
        common_inits = both if common_inits is None else (common_inits & both)
    if not common_inits:
        return None
    ordered = sorted(common_inits)
    m, n = len(policies), len(ordered)
    r_succ = np.zeros((m, n), dtype=np.float64)
    s_succ = np.zeros((m, n), dtype=np.float64)
    r_prog = np.zeros((m, n), dtype=np.float64)
    s_prog = np.zeros((m, n), dtype=np.float64)

    for i, p in enumerate(policies):
        r_by: dict[int, list[tuple[int, float]]] = {}
        for idx, ok, prog in real_map[p]:
            r_by.setdefault(idx, []).append((ok, prog))
        s_by: dict[int, list[tuple[int, float]]] = {}
        for idx, ok, prog in sim_map[p]:
            s_ok = int(prog > sim_progress_threshold) if sim_progress_threshold is not None else ok
            s_by.setdefault(idx, []).append((s_ok, prog))
        for j, idx in enumerate(ordered):
            r_succ[i, j] = float(np.mean([x[0] for x in r_by[idx]]))
            r_prog[i, j] = float(np.mean([x[1] for x in r_by[idx]]))
            s_succ[i, j] = float(np.mean([x[0] for x in s_by[idx]]))
            s_prog[i, j] = float(np.mean([x[1] for x in s_by[idx]]))
    return r_succ, s_succ, r_prog, s_prog


def _summarize_metric(
    real_vals: Sequence[float],
    sim_vals: Sequence[float],
    real_mat: np.ndarray | None,
    sim_mat: np.ndarray | None,
    *,
    n_boot: int,
    seed: int,
) -> MetricAgreement:
    rho = spearman_rho(real_vals, sim_vals)
    pol_lo, pol_hi = bootstrap_spearman(real_vals, sim_vals, n_boot=n_boot, seed=seed)
    if real_mat is not None and sim_mat is not None:
        init_lo, init_hi = bootstrap_spearman_by_init(real_mat, sim_mat, n_boot=n_boot, seed=seed + 1)
    else:
        init_lo, init_hi = float("nan"), float("nan")
    viol = mmrv(real_vals, sim_vals)
    bias, mae = bias_and_mae(real_vals, sim_vals)
    return MetricAgreement(
        spearman_rho=_clean_float(rho),
        ci_policy=(_clean_float(pol_lo), _clean_float(pol_hi)),
        ci_init=(_clean_float(init_lo), _clean_float(init_hi)),
        mmrv=_clean_float(viol),
        bias=_clean_float(bias),
        mae=_clean_float(mae),
    )


def compute_agreement(
    ws: Workspace,
    cfg: Config,
    worldmodel_name: str,
    *,
    max_steps: int | None = None,
    sim_progress_threshold: float | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> AgreementReport:
    """计算真实仿真器与指定世界模型在同一评测集上的排序一致性。"""
    task = get_task(cfg.task.name)
    spec = task.spec
    wm = get_artifact(ws, worldmodel_name, kind="worldmodel")
    if wm.task != spec.name:
        raise RoboArenaError(f"世界模型 {worldmodel_name} 属于任务 {wm.task}，当前任务是 {spec.name}")
    suite = load_suite(ws, spec.name, cfg.eval.suite)
    target_steps = max_steps if max_steps is not None else (cfg.eval.max_steps or spec.max_steps)

    real_map = _collect_episodes_by_policy(ws, suite.id, REAL, max_steps=target_steps)
    sim_map = _collect_episodes_by_policy(ws, suite.id, worldmodel_name, max_steps=target_steps)
    common = sorted(real_map.keys() & sim_map.keys())
    if not common:
        raise NotFoundError(
            f"在评测集 {spec.name}/{suite.name} 上没有同时在 real 与 {worldmodel_name} 评测过的策略"
        )

    points: list[PolicyPoint] = []
    for p in common:
        r_eps = real_map[p]
        s_eps = sim_map[p]
        n_r = len(r_eps)
        k_r = sum(ok for _, ok, _ in r_eps)
        r_lo, r_hi = wilson_interval(k_r, n_r)
        r_prog = sum(pr for _, _, pr in r_eps) / n_r

        n_s = len(s_eps)
        if sim_progress_threshold is not None:
            k_s = sum(1 for _, _, pr in s_eps if pr > sim_progress_threshold)
        else:
            k_s = sum(ok for _, ok, _ in s_eps)
        s_lo, s_hi = wilson_interval(k_s, n_s)
        s_prog = sum(pr for _, _, pr in s_eps) / n_s

        points.append(
            PolicyPoint(
                policy=p,
                n_real=n_r,
                real_rate=k_r / n_r,
                real_ci_low=r_lo,
                real_ci_high=r_hi,
                real_max_progress=r_prog,
                n_sim=n_s,
                sim_rate=k_s / n_s,
                sim_ci_low=s_lo,
                sim_ci_high=s_hi,
                sim_max_progress=s_prog,
            )
        )
    # 按真实成功率、真实平均最大进度降序排列，方便图表与阅读
    points.sort(key=lambda pt: (-pt.real_rate, -pt.real_max_progress, pt.policy))
    ordered_policies = [pt.policy for pt in points]
    matrices = _paired_init_matrices(
        ordered_policies, real_map, sim_map, sim_progress_threshold=sim_progress_threshold
    )

    real_rates = [pt.real_rate for pt in points]
    sim_rates = [pt.sim_rate for pt in points]
    real_progs = [pt.real_max_progress for pt in points]
    sim_progs = [pt.sim_max_progress for pt in points]

    sr_agree = _summarize_metric(
        real_rates,
        sim_rates,
        matrices[0] if matrices else None,
        matrices[1] if matrices else None,
        n_boot=n_boot,
        seed=seed,
    )
    mp_agree = _summarize_metric(
        real_progs,
        sim_progs,
        matrices[2] if matrices else None,
        matrices[3] if matrices else None,
        n_boot=n_boot,
        seed=seed + 100,
    )

    return AgreementReport(
        task=spec.name,
        suite=suite.name,
        worldmodel=worldmodel_name,
        n_policies=len(points),
        max_steps=target_steps,
        sim_progress_threshold=sim_progress_threshold,
        success_rate=sr_agree,
        max_progress=mp_agree,
        points=tuple(points),
    )


def compute_truncation_curve(
    ws: Workspace,
    cfg: Config,
    worldmodel_name: str,
    horizons: Sequence[int],
    *,
    n_boot: int = 2000,
) -> list[AgreementReport]:
    """在多个已评测的截断步数（max_steps）上计算排序一致性曲线（FR-E5）。"""
    out: list[AgreementReport] = []
    for h in horizons:
        try:
            out.append(compute_agreement(ws, cfg, worldmodel_name, max_steps=int(h), n_boot=n_boot))
        except NotFoundError:
            continue
    return out


@dataclass(frozen=True)
class WorldModelCompareRow:
    worldmodel: str
    backend: str
    steps: int | None
    context_frames: int | None
    val_1step_mse: float | None
    val_progress_mae: float | None
    n_policies: int
    progress_rho: float | None
    progress_ci_low: float | None
    progress_ci_high: float | None
    progress_mmrv: float | None
    success_rho: float | None
    success_mmrv: float | None
    trusted_horizon: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "worldmodel": self.worldmodel,
            "backend": self.backend,
            "steps": self.steps,
            "context_frames": self.context_frames,
            "val_1step_mse": self.val_1step_mse,
            "val_progress_mae": self.val_progress_mae,
            "n_policies": self.n_policies,
            "progress_rho": self.progress_rho,
            "progress_ci_low": self.progress_ci_low,
            "progress_ci_high": self.progress_ci_high,
            "progress_mmrv": self.progress_mmrv,
            "success_rho": self.success_rho,
            "success_mmrv": self.success_mmrv,
            "trusted_horizon": self.trusted_horizon,
        }


def _latest_openloop_horizon(ws: Workspace, task_name: str, worldmodel_name: str, wm_sha: str) -> int | None:
    """从已有开环诊断缓存（reports/openloop/*.json）读取可信视野（不触发耗时推理）。"""
    ol_dir = ws.root / "reports" / "openloop"
    if not ol_dir.is_dir():
        return None
    prefix = f"{worldmodel_name}-{wm_sha[:8]}-" if wm_sha else f"{worldmodel_name}-"
    best: tuple[int, float, int] | None = None
    for path in ol_dir.glob(f"{prefix}*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if data.get("worldmodel") != worldmodel_name or data.get("task") != task_name:
            continue
        th = data.get("trusted_horizon")
        horizon = int(data.get("horizon", 0))
        if th is None:
            continue
        cand = (horizon, path.stat().st_mtime, int(th))
        if best is None or (cand[0], cand[1]) > (best[0], best[1]):
            best = cand
    return best[2] if best is not None else None


def compare_worldmodels(
    ws: Workspace,
    cfg: Config,
    *,
    max_steps: int | None = None,
    n_boot: int = 500,
) -> tuple[str, str, int, list[WorldModelCompareRow]]:
    """汇总当前任务所有已登记世界模型的验证误差、排序一致性与可信视野，供多模型消融对比表展示（v0.4）。"""
    task = get_task(cfg.task.name)
    spec = task.spec
    suite = load_suite(ws, spec.name, cfg.eval.suite)
    target_steps = max_steps if max_steps is not None else (cfg.eval.max_steps or spec.max_steps)

    wms = list_artifacts(ws, task=spec.name, kind="worldmodel")
    out: list[WorldModelCompareRow] = []
    for wm in wms:
        params = wm.params or {}
        steps_val = int(params["steps"]) if params.get("steps") is not None else None
        ctx_val = int(params["context_frames"]) if params.get("context_frames") is not None else None
        mse_val = float(params["val_1step_mse"]) if params.get("val_1step_mse") is not None else None
        pmae_val = float(params["val_progress_mae"]) if params.get("val_progress_mae") is not None else None

        n_policies = 0
        p_rho = p_lo = p_hi = p_mmrv = s_rho = s_mmrv = None
        try:
            rep = compute_agreement(ws, cfg, wm.name, max_steps=target_steps, n_boot=n_boot)
            n_policies = rep.n_policies
            p_rho = rep.max_progress.spearman_rho
            p_lo, p_hi = rep.max_progress.ci_policy
            p_mmrv = rep.max_progress.mmrv
            s_rho = rep.success_rate.spearman_rho
            s_mmrv = rep.success_rate.mmrv
        except NotFoundError:
            pass

        trusted = _latest_openloop_horizon(ws, spec.name, wm.name, wm.sha256)
        out.append(
            WorldModelCompareRow(
                worldmodel=wm.name,
                backend=wm.backend,
                steps=steps_val,
                context_frames=ctx_val,
                val_1step_mse=mse_val,
                val_progress_mae=pmae_val,
                n_policies=n_policies,
                progress_rho=p_rho,
                progress_ci_low=p_lo,
                progress_ci_high=p_hi,
                progress_mmrv=p_mmrv,
                success_rho=s_rho,
                success_mmrv=s_mmrv,
                trusted_horizon=trusted,
            )
        )
    out.sort(
        key=lambda r: (
            r.progress_rho is None,
            -(r.progress_rho if r.progress_rho is not None else -2.0),
            r.worldmodel,
        )
    )
    return spec.name, suite.name, target_steps, out
