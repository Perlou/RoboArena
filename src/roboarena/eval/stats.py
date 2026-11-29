"""评测用的统计量。每个函数都有对手算例子的测试。"""

from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import NormalDist

import numpy as np


def wilson_interval(n_success: float, n_total: int, confidence: float = 0.95) -> tuple[float, float]:
    """成功率的 Wilson 置信区间。

    n_success 可以不是整数：重复测量折算成有效样本量之后（比例 × 有效样本数）会出现小数。

    比"均值 ± 1.96 个标准误"好在：成功数为 0 或等于总数时区间不会退化成一个点，也不会越出 [0, 1]。
    n_total 为 0 时返回 (0, 1)：没有数据，什么都不知道。
    """
    if n_total <= 0:
        return 0.0, 1.0
    if not 0 <= n_success <= n_total:
        raise ValueError(f"成功数 {n_success} 不在 0 到 {n_total} 之间")
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    p = n_success / n_total
    denom = 1 + z * z / n_total
    center = (p + z * z / (2 * n_total)) / denom
    half = z * math.sqrt(p * (1 - p) / n_total + z * z / (4 * n_total * n_total)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """McNemar 精确检验的双侧 p 值：同一组用例上比较两个配置。

    only_a 是「甲对乙错」的用例数，only_b 是「乙对甲错」的用例数；两边都对或都错的用例不带信息，不参与。
    原假设下，n = only_a + only_b 个不一致的用例各以 1/2 的概率落在任一边，所以
    p = min(1, 2 · P(X ≤ min(only_a, only_b)))，X ~ Binomial(n, 1/2)。没有不一致的用例时 p = 1。
    """
    if only_a < 0 or only_b < 0:
        raise ValueError(f"不一致的用例数不能是负数：{only_a}、{only_b}")
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n
    return min(1.0, 2 * tail)


def percentile(values: Sequence[float], q: float) -> float:
    """分位数，最近秩法：排序后第 ceil(q/100 · n) 个值（从 1 数）。q 在 0 到 100 之间；q = 0 取最小值。

    不做插值：报告的延迟总是某一次实际测到的值。空序列报错。
    """
    if not values:
        raise ValueError("空序列没有分位数")
    if not 0 <= q <= 100:
        raise ValueError(f"分位数应在 0 到 100 之间：{q}")
    ordered = sorted(values)
    return ordered[max(1, math.ceil(q / 100 * len(ordered))) - 1]


def average_ranks(values: Sequence[float]) -> list[float]:
    """把序列转为从 1 开始的平均秩（并列元素取它们所占名次的算术平均）。"""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and values[order[j]] == values[order[i]]:
            j += 1
        avg = (i + 1 + j) / 2.0  # 1-based 平均名次
        for k in range(i, j):
            ranks[order[k]] = avg
        i = j
    return ranks


def spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Spearman 秩相关系数，严格用平均秩处理并列。

    样本不足 2 个或任一侧方差为 0（全部并列）时返回 NaN，不伪造相关性。
    """
    if len(xs) != len(ys):
        raise ValueError(f"两个序列长度不一致：{len(xs)} 与 {len(ys)}")
    n = len(xs)
    if n < 2:
        return float("nan")
    rx = np.asarray(average_ranks(xs), dtype=np.float64)
    ry = np.asarray(average_ranks(ys), dtype=np.float64)
    dx = rx - rx.mean()
    dy = ry - ry.mean()
    denom = float(math.sqrt(float((dx * dx).sum()) * float((dy * dy).sum())))
    if denom == 0.0:
        return float("nan")
    return float(max(-1.0, min(1.0, float((dx * dy).sum()) / denom)))


def mmrv(real_scores: Sequence[float], sim_scores: Sequence[float]) -> float:
    """平均最大排序违例（Mean Maximum Rank Violation，出自 SIMPLER，Li et al. 2024）。

    对每个策略 i，找出所有真实表现更优（real[j] > real[i]）但在神经仿真器里未被排在前面
    （sim[i] >= sim[j]）的策略 j，取真实差距 real[j] - real[i] 的最大值，再对所有策略求平均。
    取值在 [0, 1]，越小越好；完全一致时为 0。
    """
    if len(real_scores) != len(sim_scores):
        raise ValueError(f"两个序列长度不一致：{len(real_scores)} 与 {len(sim_scores)}")
    m = len(real_scores)
    if m == 0:
        return float("nan")
    total = 0.0
    for i in range(m):
        worst = 0.0
        for j in range(m):
            if real_scores[j] > real_scores[i] and sim_scores[i] >= sim_scores[j]:
                gap = real_scores[j] - real_scores[i]
                if gap > worst:
                    worst = gap
        total += worst
    return total / m


def bias_and_mae(real_scores: Sequence[float], sim_scores: Sequence[float]) -> tuple[float, float]:
    """返回（偏差 = mean(sim - real)，平均绝对误差 = mean(|sim - real|)）。"""
    if len(real_scores) != len(sim_scores):
        raise ValueError(f"两个序列长度不一致：{len(real_scores)} 与 {len(sim_scores)}")
    if not real_scores:
        return float("nan"), float("nan")
    diffs = [s - r for r, s in zip(real_scores, sim_scores, strict=True)]
    return sum(diffs) / len(diffs), sum(abs(d) for d in diffs) / len(diffs)


def _bootstrap_percentile(samples: list[float], confidence: float) -> tuple[float, float]:
    if not samples:
        return float("nan"), float("nan")
    alpha = (1.0 - confidence) / 2.0
    arr = np.asarray(samples, dtype=np.float64)
    return float(np.quantile(arr, alpha)), float(np.quantile(arr, 1.0 - alpha))


def bootstrap_spearman(
    real_scores: Sequence[float],
    sim_scores: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """以「策略」为重采样单位的 Spearman 秩相关 bootstrap 置信区间。"""
    if len(real_scores) != len(sim_scores):
        raise ValueError("两个序列长度不一致")
    m = len(real_scores)
    if m < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    real_arr = np.asarray(real_scores, dtype=np.float64)
    sim_arr = np.asarray(sim_scores, dtype=np.float64)
    samples: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, m, size=m)
        rho = spearman_rho(real_arr[idx].tolist(), sim_arr[idx].tolist())
        if not math.isnan(rho):
            samples.append(rho)
    return _bootstrap_percentile(samples, confidence)


def bootstrap_spearman_by_init(
    real_matrix: np.ndarray,
    sim_matrix: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """以「评测初始状态」为配对重采样单位的 Spearman 秩相关 bootstrap 置信区间。

    real_matrix、sim_matrix 形状均为 [M, N_inits]（M 个策略 × N_inits 个相同初始状态）。
    """
    if real_matrix.shape != sim_matrix.shape or real_matrix.ndim != 2:
        raise ValueError(f"输入应为同形状二维矩阵 [M, N]，实际是 {real_matrix.shape} 与 {sim_matrix.shape}")
    m, n_inits = real_matrix.shape
    if m < 2 or n_inits < 1:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    samples: list[float] = []
    for _ in range(n_boot):
        cols = rng.integers(0, n_inits, size=n_inits)
        r_mean = real_matrix[:, cols].mean(axis=1).tolist()
        s_mean = sim_matrix[:, cols].mean(axis=1).tolist()
        rho = spearman_rho(r_mean, s_mean)
        if not math.isnan(rho):
            samples.append(rho)
    return _bootstrap_percentile(samples, confidence)
