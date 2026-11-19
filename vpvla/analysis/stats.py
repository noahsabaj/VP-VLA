"""Exact nonparametric tests, confidence intervals, calibration, and Holm correction (NumPy only)."""

from __future__ import annotations

import math

import numpy as np


def mcnemar(base: np.ndarray, new: np.ndarray) -> tuple[int, int, float]:
    """Exact two-sided McNemar test on paired 0/1 outcomes: (better, worse, p)."""
    better = int((new > base).sum())
    worse = int((new < base).sum())
    n, k = better + worse, min(better, worse)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    return better, worse, p


def sign_flip(d: np.ndarray, scale: int = 1) -> float:
    """Exact two-sided paired sign-flip test of mean(d) = 0 (reduces to exact McNemar for 0/1)."""
    z = np.round(d * scale).astype(int)
    if not np.allclose(z, d * scale):
        raise ValueError("d * scale must be integers for exact sign-flip test")
    obs, nz = abs(int(z.sum())), np.abs(z[z != 0])
    if len(nz) == 0:
        return 1.0
    total = int(nz.sum())
    dist = np.zeros(2 * total + 1, dtype=np.float64)
    dist[total] = 1.0
    for x in nz:
        dist = 0.5 * (np.roll(dist, int(x)) + np.roll(dist, -int(x)))
    return float(min(1.0, dist[np.abs(np.arange(-total, total + 1)) >= obs].sum()))


def auc(p: np.ndarray, y: np.ndarray) -> float:
    higher = y[:, None] > y[None, :]
    if not higher.any():
        return float("nan")
    above = (p[:, None] > p[None, :]) & higher
    tied = (p[:, None] == p[None, :]) & higher
    return float(above.sum() + 0.5 * tied.sum()) / float(higher.sum())


def auc_ranks(p: np.ndarray, y: np.ndarray) -> float:
    yb = np.asarray(y).astype(bool)
    m, n = int(yb.sum()), int((~yb).sum())
    if m == 0 or n == 0:
        return float("nan")
    _, inv, counts = np.unique(p, return_inverse=True, return_counts=True)
    midrank = (np.cumsum(counts) - (counts - 1) / 2.0)[inv]
    return float((midrank[yb].sum() - m * (m + 1) / 2.0) / (m * n))


def delong(p_a: np.ndarray, p_b: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """DeLong's paired test for equal AUCs (1988): (auc_a, auc_b, two-sided p)."""
    yb = np.asarray(y).astype(bool)
    m, n = int(yb.sum()), int((~yb).sum())
    if m < 2 or n < 2:
        raise ValueError("DeLong's test needs at least 2 episodes of each label")
    v10, v01 = [], []
    for p in (np.asarray(p_a, float), np.asarray(p_b, float)):
        psi = (p[yb][:, None] > p[~yb][None, :]) + 0.5 * (p[yb][:, None] == p[~yb][None, :])
        v10.append(psi.mean(1))
        v01.append(psi.mean(0))
    a, b = float(v10[0].mean()), float(v10[1].mean())
    s10, s01 = np.cov(np.vstack(v10)), np.cov(np.vstack(v01))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    if var <= 1e-15:
        return a, b, 1.0 if abs(a - b) < 1e-12 else 0.0
    return a, b, float(math.erfc(abs(a - b) / math.sqrt(var) / math.sqrt(2)))


def logloss(p: np.ndarray, y: np.ndarray) -> float:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def calibration_bins(p: np.ndarray, y: np.ndarray, bins: int = 10) -> list[tuple[float, float, int, float, float]]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return [
        (
            float(edges[b]),
            float(edges[b + 1]),
            int((idx == b).sum()),
            float(p[idx == b].mean()),
            float(y[idx == b].mean()),
        )
        for b in range(bins)
        if (idx == b).any()
    ]


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    return float(sum(n * abs(mp - my) for _, _, n, mp, my in calibration_bins(p, y, bins)) / len(p))


def bootstrap_interval(
    v: np.ndarray,
    strata: np.ndarray,
    draws: int = 10000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Stratified percentile bootstrap confidence interval for mean(v)."""
    rng = np.random.default_rng(seed)
    sums = np.zeros(draws, dtype=np.float64)
    for k in sorted(set(strata.tolist())):
        g = v[strata == k]
        sums += g[rng.integers(0, len(g), size=(draws, len(g)))].sum(1)
    lo, hi = np.quantile(sums / len(v), [(1.0 - level) / 2.0, (1.0 + level) / 2.0])
    return float(lo), float(hi)


def fleiss_kappa(v: np.ndarray) -> float:
    n = v.shape[1]
    if n < 2:
        return float("nan")
    k = v.sum(1)
    agree = ((k * (k - 1) + (n - k) * (n - k - 1)) / (n * (n - 1))).mean()
    q = v.mean()
    chance = q**2 + (1.0 - q) ** 2
    return float((agree - chance) / (1.0 - chance)) if chance < 1.0 else float("nan")


def unit_sums(v: np.ndarray, units: np.ndarray) -> np.ndarray:
    names = sorted(set(np.asarray(units).tolist()))
    pos = {u: i for i, u in enumerate(names)}
    out = np.zeros(len(names), dtype=np.float64)
    np.add.at(out, [pos[u] for u in np.asarray(units).tolist()], np.asarray(v, dtype=np.float64))
    return out


def cluster_bootstrap_interval(
    v: np.ndarray,
    units: np.ndarray,
    draws: int = 10000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    sums = unit_sums(v, units)
    sizes = unit_sums(np.ones(len(v), dtype=np.float64), units)
    idx = np.random.default_rng(seed).integers(0, len(sums), size=(draws, len(sums)))
    lo, hi = np.quantile(sums[idx].sum(1) / sizes[idx].sum(1), [(1.0 - level) / 2.0, (1.0 + level) / 2.0])
    return float(lo), float(hi)


def holm(ps: list[float], alpha: float = 0.05) -> list[bool]:
    """Holm step-down familywise error rate control at level `alpha`."""
    out = [False] * len(ps)
    for rank, i in enumerate(np.argsort(ps, kind="stable")):
        if ps[i] >= alpha / (len(ps) - rank):
            break
        out[i] = True
    return out


def mh_risk_difference(y: np.ndarray, exposed: np.ndarray, strata: np.ndarray) -> float:
    """Mantel-Haenszel risk difference stratified by `strata`."""
    num = den = 0.0
    exp_b = np.asarray(exposed, dtype=bool)
    for k in sorted(set(np.asarray(strata).tolist())):
        e, u = (strata == k) & exp_b, (strata == k) & ~exp_b
        n1, n0 = int(e.sum()), int(u.sum())
        if n1 and n0:
            w = n1 * n0 / (n1 + n0)
            num += w * (float(y[e].mean()) - float(y[u].mean()))
            den += w
    return num / den if den else float("nan")
