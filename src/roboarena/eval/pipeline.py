"""幂等的一键离线流水线（G1、架构第 8 节）：数据 → 评测集 → 策略库 → 真实评测 → 世界模型 → 神经评测 → 报告。

已完成且输入未变的步骤自动跳过，可随时中断重跑。不含大模型应用层。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from roboarena.config import Config
from roboarena.core.errors import NotFoundError
from roboarena.core.log import get_logger
from roboarena.data.dataset import build_dataset, load_dataset
from roboarena.eval import service
from roboarena.eval.report import generate_report
from roboarena.policies.zoo import build_zoo
from roboarena.store.registry import get_artifact, list_artifacts
from roboarena.store.suites import has_suite
from roboarena.store.workspace import Workspace
from roboarena.tasks import get_task
from roboarena.worldmodel.train import train_worldmodel

log = get_logger(__name__)


@dataclass(frozen=True)
class PipelineResult:
    task: str
    dataset: str
    suite: str
    worldmodel: str
    n_policies: int
    report_path: Path
    skipped: tuple[str, ...]


def run_pipeline(
    ws: Workspace,
    cfg: Config,
    *,
    worldmodel_name: str = "wm-latent",
    openloop_horizon: int = 50,
    openloop_episodes: int = 32,
) -> PipelineResult:
    """按配置依次执行机器人一侧的全部离线步骤，已存在的产物自动跳过。"""
    task_name = get_task(cfg.task.name).spec.name
    skipped: list[str] = []

    # 1) 数据集
    ds_name = cfg.worldmodel.dataset or cfg.data.name
    try:
        load_dataset(ws, task_name, cfg.data.name)
        skipped.append(f"dataset:{cfg.data.name}")
    except NotFoundError:
        build_dataset(ws, cfg)
    if ds_name != cfg.data.name:
        load_dataset(ws, task_name, ds_name)

    # 2) 评测集
    if has_suite(ws, task_name, cfg.eval.suite):
        skipped.append(f"suite:{cfg.eval.suite}")
    else:
        service.create_suite(ws, cfg)

    # 3) 策略库（build_zoo 内部跳过已有策略）
    names, created = build_zoo(ws, cfg)
    if not created:
        skipped.append("zoo")
    all_policies = [a.name for a in list_artifacts(ws, task=task_name, kind="policy")]

    # 4) 真实仿真器评测（run_eval 内部跳过已有同键评测）
    for p_name in all_policies:
        out = service.run_eval(ws, cfg, p_name, service.REAL)
        if out.skipped:
            skipped.append(f"eval:{p_name}@real")

    # 5) 世界模型
    try:
        get_artifact(ws, worldmodel_name, kind="worldmodel")
        skipped.append(f"worldmodel:{worldmodel_name}")
    except NotFoundError:
        train_worldmodel(ws, cfg, worldmodel_name)

    # 6) 神经仿真器评测
    for p_name in all_policies:
        out = service.run_eval(ws, cfg, p_name, worldmodel_name)
        if out.skipped:
            skipped.append(f"eval:{p_name}@{worldmodel_name}")

    # 7) 报告与图表
    report_path = generate_report(
        ws,
        cfg,
        worldmodel_name,
        openloop_horizon=openloop_horizon,
        openloop_episodes=openloop_episodes,
    )
    log.info(
        "离线流水线完成",
        extra={
            "task": task_name,
            "worldmodel": worldmodel_name,
            "policies": len(all_policies),
            "report": str(report_path),
        },
    )
    return PipelineResult(
        task=task_name,
        dataset=ds_name,
        suite=cfg.eval.suite,
        worldmodel=worldmodel_name,
        n_policies=len(names),
        report_path=report_path,
        skipped=tuple(skipped),
    )
