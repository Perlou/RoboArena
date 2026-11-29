"""M4 一致性分析、开环诊断、报告生成与一键流水线测试（FR-E3、FR-E4、FR-E7、G1）。"""

from __future__ import annotations

import math

import numpy as np
import pytest

from roboarena.cli import main
from roboarena.config import load_config
from roboarena.eval.agreement import compute_agreement, compute_truncation_curve
from roboarena.eval.openloop import calibrate_progress_threshold, run_openloop
from roboarena.eval.pipeline import run_pipeline
from roboarena.eval.report import generate_report
from roboarena.eval.stats import (
    average_ranks,
    bias_and_mae,
    bootstrap_spearman,
    bootstrap_spearman_by_init,
    mmrv,
    spearman_rho,
)
from roboarena.store.workspace import Workspace

from .conftest import QUICK

# ---- 统计函数对手算例子（FR-E3） ----


def test_average_ranks_and_spearman_hand_calculated():
    assert average_ranks([10, 20, 20, 40]) == [1.0, 2.5, 2.5, 4.0]
    assert average_ranks([5, 5, 5]) == [2.0, 2.0, 2.0]

    assert spearman_rho([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman_rho([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)
    assert math.isnan(spearman_rho([1, 2, 3], [0, 0, 0]))
    assert math.isnan(spearman_rho([1], [1]))

    # 手算含并列的例子：
    # x = [0, 0, 0.5, 1.0] -> rx = [1.5, 1.5, 3, 4], mean = 2.5, dx = [-1, -1, 0.5, 1.5], sum(dx^2) = 4.5
    # y = [0.1, 0.2, 0.8, 0.4] -> ry = [1, 2, 4, 3], mean = 2.5, dy = [-1.5, -0.5, 1.5, 0.5], sum(dy^2) = 5.0
    # sum(dx*dy) = 1.5 + 0.5 + 0.75 + 0.75 = 3.5 -> rho = 3.5 / sqrt(22.5)
    expected = 3.5 / math.sqrt(4.5 * 5.0)
    assert spearman_rho([0, 0, 0.5, 1.0], [0.1, 0.2, 0.8, 0.4]) == pytest.approx(expected, abs=1e-12)


def test_mmrv_and_bias_mae_hand_calculated():
    # 完全同序：MMRV = 0
    assert mmrv([0.1, 0.4, 0.8], [0.2, 0.5, 0.9]) == pytest.approx(0.0)
    # 仅后两个交换：real=[0.1, 0.5, 0.9], sim=[0.1, 0.9, 0.5]
    # i=0 (0.1): j=1,2 都有 sim[0] < sim[j]，违例 0
    # i=1 (0.5): j=2 (0.9) 满足 sim[1]=0.9 >= sim[2]=0.5，违例 0.9 - 0.5 = 0.4
    # i=2 (0.9): 无更大 real，违例 0 -> MMRV = 0.4 / 3
    assert mmrv([0.1, 0.5, 0.9], [0.1, 0.9, 0.5]) == pytest.approx(0.4 / 3.0)
    # 完全反序：real=[0.0, 0.5, 1.0], sim=[1.0, 0.5, 0.0]
    # i=0 违例 1.0，i=1 违例 0.5，i=2 违例 0.0 -> MMRV = 0.5
    assert mmrv([0.0, 0.5, 1.0], [1.0, 0.5, 0.0]) == pytest.approx(0.5)
    # 神经仿真器全输出常数 0：无法区分任何策略 -> i=0 违例 1.0, i=1 违例 0.5, i=2 违例 0.0 -> MMRV = 0.5
    assert mmrv([0.0, 0.5, 1.0], [0.0, 0.0, 0.0]) == pytest.approx(0.5)

    bias, mae = bias_and_mae([0.2, 0.6, 0.8], [0.1, 0.8, 0.5])
    assert bias == pytest.approx((-0.1 + 0.2 - 0.3) / 3.0)
    assert mae == pytest.approx((0.1 + 0.2 + 0.3) / 3.0)


def test_bootstrap_intervals_are_seeded_and_bounded():
    r = [0.0, 0.1, 0.2, 0.4, 0.6, 0.8]
    s = [0.05, 0.12, 0.3, 0.35, 0.7, 0.9]
    lo, hi = bootstrap_spearman(r, s, n_boot=500, seed=7)
    assert (lo, hi) == bootstrap_spearman(r, s, n_boot=500, seed=7)
    assert -1.0 <= lo <= hi <= 1.0 and hi > 0.8

    rng = np.random.default_rng(0)
    rm = rng.uniform(0, 1, size=(6, 20))
    sm = rm + rng.normal(0, 0.1, size=(6, 20))
    ilo, ihi = bootstrap_spearman_by_init(rm, sm, n_boot=500, seed=7)
    assert (ilo, ihi) == bootstrap_spearman_by_init(rm, sm, n_boot=500, seed=7)
    assert -1.0 <= ilo <= ihi <= 1.0


# ---- 端到端冒烟：pipeline（幂等）、agreement、openloop、calibrate、report、CLI ----


def test_pipeline_agreement_openloop_report_and_cli_e2e(tmp_path, capsys):
    ws_root = tmp_path / "ws"
    cfg = load_config(
        QUICK,
        [
            f'workspace.root="{ws_root}"',
            "policy.steps=10",
            "policy.eval_every=10",
            "policy.snapshots=[]",
            "zoo.diffusion=false",
            "zoo.n_demos=[]",
            "zoo.exec_noise=[0.3]",
            "worldmodel.steps=15",
            "worldmodel.eval_every=15",
            "eval.n_inits=8",
            "eval.max_steps=10",
        ],
    )

    with Workspace(cfg.workspace.root) as ws:
        res1 = run_pipeline(ws, cfg, worldmodel_name="wm-pipe", openloop_horizon=6, openloop_episodes=4)
        assert res1.report_path.exists()
        assert res1.n_policies >= 3
        report_text = res1.report_path.read_text(encoding="utf-8")
        assert "# 评测与一致性报告：toy / wm-pipe" in report_text
        for svg in ("leaderboard.svg", "agreement_success.svg", "agreement_progress.svg", "openloop.svg"):
            content = (res1.report_path.parent / svg).read_text(encoding="utf-8")
            assert content.startswith("<svg ") and "</svg>" in content

        # 第二次运行流水线必须幂等跳过已有产物
        res2 = run_pipeline(ws, cfg, worldmodel_name="wm-pipe", openloop_horizon=6, openloop_episodes=4)
        assert "dataset:main" in res2.skipped and "worldmodel:wm-pipe" in res2.skipped
        assert "zoo" in res2.skipped

        # agreement 与截断曲线、openloop 缓存命中、验证集阈值校准
        agr = compute_agreement(ws, cfg, "wm-pipe", n_boot=200)
        assert agr.n_policies == res1.n_policies
        cal = calibrate_progress_threshold(ws, cfg, "wm-pipe")
        assert 0.5 <= cal["threshold"] <= 0.98
        agr_cal = compute_agreement(ws, cfg, "wm-pipe", sim_progress_threshold=cal["threshold"], n_boot=200)
        assert agr_cal.sim_progress_threshold == cal["threshold"]

        trunc = compute_truncation_curve(ws, cfg, "wm-pipe", [10, 999], n_boot=100)
        assert [t.max_steps for t in trunc] == [10]

        ol1 = run_openloop(ws, cfg, "wm-pipe", horizon=6, n_episodes=4)
        ol2 = run_openloop(ws, cfg, "wm-pipe", horizon=6, n_episodes=4)
        assert ol1 == ol2 and len(ol1.curve) == ol1.horizon
        assert 0 <= ol1.trusted_horizon <= ol1.horizon

        # generate_report 单独调用到自定义目录
        custom = generate_report(
            ws,
            cfg,
            "wm-pipe",
            out_dir=tmp_path / "custom_rep",
            openloop_horizon=6,
            openloop_episodes=4,
            n_boot=100,
        )
        assert custom.exists()

    # CLI 命令实跑验证
    base = [
        "--config",
        str(QUICK),
        "--set",
        f'workspace.root="{ws_root}"',
        "--set",
        "eval.max_steps=10",
    ]
    capsys.readouterr()
    assert main(["eval", "agreement", "--worldmodel", "wm-pipe", "--n-boot", "100", *base]) == 0
    assert "Spearman" in capsys.readouterr().out
    assert (
        main(["eval", "openloop", "--worldmodel", "wm-pipe", "--horizon", "6", "--episodes", "4", *base]) == 0
    )
    assert "可信视野" in capsys.readouterr().out
    assert main(["report", "--worldmodel", "wm-pipe", "--horizon", "6", "--episodes", "4", *base]) == 0
    assert "已生成报告与图表" in capsys.readouterr().out
