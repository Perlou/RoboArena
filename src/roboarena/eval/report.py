"""报告与 SVG 图表生成（FR-E7）：完全由工作区结果库与缓存现算，不引入外部绘图库。

生成三张矢量图（与前端三种图表口径一致）：
1. leaderboard.svg：各策略在真实与神经仿真器上的成功率与 95% Wilson 区间条形图
2. agreement_success.svg & agreement_progress.svg：真实对神经仿真器散点图（带误差线与 y=x 线）
3. openloop.svg：开环误差曲线、静止基线、预注册阈值与可信视野标记
"""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Literal

from roboarena.config import Config
from roboarena.eval import service
from roboarena.eval.agreement import AgreementReport, compute_agreement
from roboarena.eval.openloop import OpenLoopReport, run_openloop
from roboarena.store.workspace import Workspace


def _fmt(v: float | None, digits: int = 3) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def _fmt_ci(ci: tuple[float | None, float | None]) -> str:
    if ci[0] is None or ci[1] is None:
        return "—"
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def render_agreement_scatter_svg(
    report: AgreementReport,
    metric: Literal["success_rate", "max_progress"] = "max_progress",
) -> str:
    """绘制真实 vs 神经仿真器散点图（含 y=x 对角线与 95% Wilson 误差线）。"""
    width, height = 560, 440
    left, right, top, bottom = 72, 28, 52, 62
    pw, ph = width - left - right, height - top - bottom
    is_sr = metric == "success_rate"
    ma = report.success_rate if is_sr else report.max_progress
    title = (
        f"成功率一致性（{report.worldmodel}，M={report.n_policies}）"
        if is_sr
        else f"平均最大进度一致性（{report.worldmodel}，M={report.n_policies}）"
    )
    subtitle = (
        f"Spearman ρ = {_fmt(ma.spearman_rho)}  95% CI(policy) {_fmt_ci(ma.ci_policy)}  "
        f"MMRV = {_fmt(ma.mmrv)}  MAE = {_fmt(ma.mae)}"
    )

    def sx(v: float) -> float:
        return left + max(0.0, min(1.0, v)) * pw

    def sy(v: float) -> float:
        return top + (1.0 - max(0.0, min(1.0, v))) * ph

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{left}" y="22" font-family="system-ui,sans-serif" font-size="14" font-weight="600" fill="#111827">{escape(title)}</text>',
        f'<text x="{left}" y="40" font-family="system-ui,sans-serif" font-size="11" fill="#4b5563">{escape(subtitle)}</text>',
    ]
    # 网格与刻度
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        x, y = sx(tick), sy(tick)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{height - bottom}" stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" font-family="system-ui,sans-serif" font-size="10" fill="#6b7280">{tick:.1f}</text>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{height - bottom + 16}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="10" fill="#6b7280">{tick:.1f}</text>'
        )

    # 坐标轴与 y = x 参考线
    parts.append(
        f'<rect x="{left}" y="{top}" width="{pw}" height="{ph}" fill="none" stroke="#9ca3af" stroke-width="1"/>'
    )
    parts.append(
        f'<line x1="{sx(0):.1f}" y1="{sy(0):.1f}" x2="{sx(1):.1f}" y2="{sy(1):.1f}" stroke="#9ca3af" stroke-dasharray="4 4" stroke-width="1.2"/>'
    )
    xlabel = "真实仿真器（real）成功率" if is_sr else "真实仿真器（real）平均最大进度"
    ylabel = (
        f"神经仿真器（{report.worldmodel}）成功率"
        if is_sr
        else f"神经仿真器（{report.worldmodel}）平均最大进度"
    )
    parts.append(
        f'<text x="{left + pw / 2:.1f}" y="{height - 16}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="11" fill="#374151">{escape(xlabel)}</text>'
    )
    parts.append(
        f'<text x="18" y="{top + ph / 2:.1f}" transform="rotate(-90 18 {top + ph / 2:.1f})" text-anchor="middle" font-family="system-ui,sans-serif" font-size="11" fill="#374151">{escape(ylabel)}</text>'
    )

    # 数据点与误差线
    for pt in report.points:
        xv = pt.real_rate if is_sr else pt.real_max_progress
        yv = pt.sim_rate if is_sr else pt.sim_max_progress
        cx, cy = sx(xv), sy(yv)
        if is_sr:
            parts.append(
                f'<line x1="{sx(pt.real_ci_low):.1f}" y1="{cy:.1f}" x2="{sx(pt.real_ci_high):.1f}" y2="{cy:.1f}" stroke="#93c5fd" stroke-width="1.4"/>'
            )
            parts.append(
                f'<line x1="{cx:.1f}" y1="{sy(pt.sim_ci_low):.1f}" x2="{cx:.1f}" y2="{sy(pt.sim_ci_high):.1f}" stroke="#93c5fd" stroke-width="1.4"/>'
            )
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.2" fill="#2563eb" stroke="#ffffff" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{cx + 6:.1f}" y="{cy - 4:.1f}" font-family="system-ui,sans-serif" font-size="9" fill="#1f2937">{escape(pt.policy)}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_openloop_svg(ol: OpenLoopReport) -> str:
    """绘制开环误差曲线、复制第 0 帧基线、阈值线与可信视野标记。"""
    width, height = 620, 380
    left, right, top, bottom = 74, 28, 54, 56
    pw, ph = width - left - right, height - top - bottom
    max_step = max(ol.horizon, 1)
    y_max = max(
        ol.pixel_threshold * 1.4,
        max((max(p.mse, p.copy_init_mse) for p in ol.curve), default=0.01) * 1.1,
    )

    def sx(step: float) -> float:
        return left + (step - 1) / max(max_step - 1, 1) * pw

    def sy(val: float) -> float:
        return top + (1.0 - min(val, y_max) / max(y_max, 1e-9)) * ph

    title = f"开环误差曲线（{ol.worldmodel}，{ol.split} {ol.n_episodes} 回合，H={ol.horizon}）"
    subtitle = (
        f"可信视野：综合 {ol.trusted_horizon} 步（画面 ≤{ol.pixel_threshold}: {ol.trusted_horizon_pixel} 步，"
        f"进度 MAE ≤{ol.progress_threshold}: {ol.trusted_horizon_progress} 步）"
    )
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{left}" y="22" font-family="system-ui,sans-serif" font-size="14" font-weight="600" fill="#111827">{escape(title)}</text>',
        f'<text x="{left}" y="40" font-family="system-ui,sans-serif" font-size="11" fill="#4b5563">{escape(subtitle)}</text>',
        f'<rect x="{left}" y="{top}" width="{pw}" height="{ph}" fill="none" stroke="#9ca3af" stroke-width="1"/>',
    ]

    for i in range(5):
        val = y_max * i / 4.0
        y = sy(val)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" font-family="system-ui,sans-serif" font-size="10" fill="#6b7280">{val:.4f}</text>'
        )

    # 阈值线与可信视野垂线
    ty = sy(ol.pixel_threshold)
    parts.append(
        f'<line x1="{left}" y1="{ty:.1f}" x2="{width - right}" y2="{ty:.1f}" stroke="#ef4444" stroke-dasharray="5 4" stroke-width="1.2"/>'
    )
    if ol.trusted_horizon_pixel > 0:
        tx = sx(ol.trusted_horizon_pixel)
        parts.append(
            f'<line x1="{tx:.1f}" y1="{top}" x2="{tx:.1f}" y2="{height - bottom}" stroke="#10b981" stroke-dasharray="4 3" stroke-width="1.4"/>'
        )

    def polyline(vals: list[tuple[int, float]], color: str, dash: str = "") -> str:
        pts = " ".join(f"{sx(s):.1f},{sy(v):.1f}" for s, v in vals)
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        return f'<polyline fill="none" stroke="{color}" stroke-width="2"{extra} points="{pts}"/>'

    if ol.curve:
        parts.append(polyline([(p.step, p.copy_init_mse) for p in ol.curve], "#9ca3af", "4 3"))
        parts.append(polyline([(p.step, p.mse) for p in ol.curve], "#2563eb"))

    # X 轴刻度
    ticks = sorted({1, max_step, *(s for s in range(10, max_step, max(10, max_step // 5)))})
    for s in ticks:
        x = sx(s)
        parts.append(
            f'<text x="{x:.1f}" y="{height - bottom + 16}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="10" fill="#6b7280">{s}</text>'
        )

    parts.append(
        f'<text x="{left + pw / 2:.1f}" y="{height - 14}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="11" fill="#374151">展开步数 k（蓝：神经仿真器；灰虚线：静止第 0 帧基线；红虚线：阈值 {ol.pixel_threshold}）</text>'
    )
    parts.append(
        f'<text x="18" y="{top + ph / 2:.1f}" transform="rotate(-90 18 {top + ph / 2:.1f})" text-anchor="middle" font-family="system-ui,sans-serif" font-size="11" fill="#374151">像素 MSE（[0, 1]）</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_leaderboard_svg(
    real_rows: list[service.LeaderboardRow],
    sim_rows: list[service.LeaderboardRow],
    worldmodel: str,
) -> str:
    """绘制真实 vs 神经仿真器成功率对比条形图（含 95% Wilson 区间）。"""
    sim_by = {r.policy: r for r in sim_rows}
    policies = [r.policy for r in real_rows]
    row_h = 28
    left, right, top, bottom = 140, 32, 48, 36
    width = 640
    height = max(160, top + bottom + len(policies) * row_h)
    pw = width - left - right

    def sx(v: float) -> float:
        return left + max(0.0, min(1.0, v)) * pw

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{left}" y="22" font-family="system-ui,sans-serif" font-size="14" font-weight="600" fill="#111827">策略成功率对比：real（蓝）vs {escape(worldmodel)}（橙），含 95% Wilson 区间</text>',
    ]
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        x = sx(tick)
        parts.append(
            f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{height - bottom}" stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{height - bottom + 16}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="10" fill="#6b7280">{tick:.1f}</text>'
        )

    for i, r in enumerate(real_rows):
        y = top + i * row_h
        parts.append(
            f'<text x="{left - 8}" y="{y + 16}" text-anchor="end" font-family="system-ui,sans-serif" font-size="10" fill="#1f2937">{escape(r.policy)}</text>'
        )
        # real 条 + CI
        parts.append(
            f'<rect x="{left}" y="{y + 4}" width="{max(1.0, sx(r.rate) - left):.1f}" height="8" fill="#2563eb" rx="2"/>'
        )
        parts.append(
            f'<line x1="{sx(r.ci_low):.1f}" y1="{y + 8}" x2="{sx(r.ci_high):.1f}" y2="{y + 8}" stroke="#1e3a8a" stroke-width="1.4"/>'
        )
        if (s := sim_by.get(r.policy)) is not None:
            parts.append(
                f'<rect x="{left}" y="{y + 14}" width="{max(1.0, sx(s.rate) - left):.1f}" height="8" fill="#f59e0b" rx="2"/>'
            )
            parts.append(
                f'<line x1="{sx(s.ci_low):.1f}" y1="{y + 18}" x2="{sx(s.ci_high):.1f}" y2="{y + 18}" stroke="#92400e" stroke-width="1.4"/>'
            )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_report_markdown(
    agreement: AgreementReport,
    openloop: OpenLoopReport,
    *,
    charts: dict[str, str],
) -> str:
    """生成 Markdown 评测报告，表内所有数字直接来自 AgreementReport 与 OpenLoopReport。"""
    sr, mp = agreement.success_rate, agreement.max_progress
    lines = [
        f"# 评测与一致性报告：{agreement.task} / {agreement.worldmodel}",
        "",
        f"- 评测集：`{agreement.suite}` ｜ 策略数：{agreement.n_policies} ｜ 步数上限：`{agreement.max_steps or '默认'}`",
        f"- 开环诊断数据集：`{openloop.dataset}`（`{openloop.split}`，指纹 `{openloop.dataset_fp[:12]}`，{openloop.n_episodes} 回合，视野 {openloop.horizon} 步）",
        "",
        "## 1. 排序一致性汇总（RQ1）",
        "",
        "| 口径 | Spearman ρ | 95% CI（按策略） | 95% CI（按初始状态） | MMRV | Bias | MAE |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        f"| 成功率 | {_fmt(sr.spearman_rho)} | {_fmt_ci(sr.ci_policy)} | {_fmt_ci(sr.ci_init)} | {_fmt(sr.mmrv)} | {_fmt(sr.bias)} | {_fmt(sr.mae)} |",
        f"| 平均最大进度 | {_fmt(mp.spearman_rho)} | {_fmt_ci(mp.ci_policy)} | {_fmt_ci(mp.ci_init)} | {_fmt(mp.mmrv)} | {_fmt(mp.bias)} | {_fmt(mp.mae)} |",
        "",
        f"![平均最大进度散点图](./{charts['agreement_progress']})",
        "",
        f"![成功率散点图](./{charts['agreement_success']})",
        "",
        "## 2. 逐策略对比",
        "",
        "| 策略 | real 成功率（95% CI） | 神经成功率（95% CI） | real 平均最大进度 | 神经平均最大进度 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for pt in agreement.points:
        lines.append(
            f"| {pt.policy} | {pt.real_rate:.3f} [{pt.real_ci_low:.3f}, {pt.real_ci_high:.3f}] | "
            f"{pt.sim_rate:.3f} [{pt.sim_ci_low:.3f}, {pt.sim_ci_high:.3f}] | "
            f"{pt.real_max_progress:.3f} | {pt.sim_max_progress:.3f} |"
        )

    lines += [
        "",
        f"![排行榜对比](./{charts['leaderboard']})",
        "",
        "## 3. 开环诊断与可信视野（RQ2）",
        "",
        f"- 画面可信视野（像素 MSE ≤ `{openloop.pixel_threshold}`，即 PSNR ≥ 23.0 dB）：**{openloop.trusted_horizon_pixel} 步**",
        f"- 进度可信视野（开环进度 MAE ≤ `{openloop.progress_threshold}`）：**{openloop.trusted_horizon_progress} 步**",
        f"- 综合可信视野（取较小值）：**{openloop.trusted_horizon} 步**",
        "",
        "| 步数 k | 预测 MSE | 预测 PSNR (dB) | 静止基线 MSE | 单步复制 MSE | 进度 MAE |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    key_steps = {1, 2, 5, 10, 20, 30, 50, openloop.horizon}
    for p in openloop.curve:
        if p.step in key_steps or openloop.horizon <= 10:
            lines.append(
                f"| {p.step} | {p.mse:.6f} | {p.psnr:.2f} | {p.copy_init_mse:.6f} | {p.copy_prev_mse:.6f} | {_fmt(p.progress_mae, 4)} |"
            )
    lines += ["", f"![开环误差曲线](./{charts['openloop']})", ""]
    return "\n".join(lines)


def generate_report(
    ws: Workspace,
    cfg: Config,
    worldmodel_name: str,
    *,
    out_dir: Path | None = None,
    max_steps: int | None = None,
    openloop_horizon: int = 50,
    openloop_episodes: int = 32,
    n_boot: int = 2000,
) -> Path:
    """从结果库生成完整 Markdown 报告与三张矢量图，返回 REPORT.md 路径。"""
    target = out_dir or (ws.root / "reports" / worldmodel_name)
    target.mkdir(parents=True, exist_ok=True)

    agreement = compute_agreement(ws, cfg, worldmodel_name, max_steps=max_steps, n_boot=n_boot)
    openloop = run_openloop(ws, cfg, worldmodel_name, horizon=openloop_horizon, n_episodes=openloop_episodes)
    real_board = service.leaderboard(ws, cfg, sim=service.REAL)
    sim_board = service.leaderboard(ws, cfg, sim=worldmodel_name)

    charts = {
        "leaderboard": "leaderboard.svg",
        "agreement_success": "agreement_success.svg",
        "agreement_progress": "agreement_progress.svg",
        "openloop": "openloop.svg",
    }
    (target / charts["leaderboard"]).write_text(
        render_leaderboard_svg(real_board, sim_board, worldmodel_name), encoding="utf-8"
    )
    (target / charts["agreement_success"]).write_text(
        render_agreement_scatter_svg(agreement, "success_rate"), encoding="utf-8"
    )
    (target / charts["agreement_progress"]).write_text(
        render_agreement_scatter_svg(agreement, "max_progress"), encoding="utf-8"
    )
    (target / charts["openloop"]).write_text(render_openloop_svg(openloop), encoding="utf-8")

    md = render_report_markdown(agreement, openloop, charts=charts)
    report_path = target / "REPORT.md"
    report_path.write_text(md, encoding="utf-8")
    return report_path
