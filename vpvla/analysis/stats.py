"""Exact nonparametric tests, confidence intervals, and Holm correction (NumPy only)."""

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
