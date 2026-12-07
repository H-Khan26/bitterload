"""Within-study rank association for small n: Spearman and partial Spearman with intervals.

Studies hold about ten treatments, so every estimate carries a bootstrap percentile interval
over rows and a permutation p-value: exact over all n! orderings up to EXACT_LIMIT rows, Monte
Carlo above. The partial Spearman is the correlation of rank residuals after a linear fit on the
control's ranks; its permutation test shuffles the predictor's residuals (Kennedy 1995).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

import numpy as np
from scipy import stats

EXACT_LIMIT = 9
DRAWS = 10_000


@dataclass(frozen=True)
class Association:
    n: int
    rho: float
    low: float  # bootstrap percentile interval
    high: float
    p_value: float  # two-sided permutation p-value
    p_method: str  # exact | monte-carlo
    bootstrap_valid: int  # resamples with a defined statistic


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    scale = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / scale) if scale > 1e-12 else float("nan")


def _residual(target: np.ndarray, control: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones_like(control), control])
    coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
    return target - design @ coefficients


def _pair(x: np.ndarray, y: np.ndarray, z: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """The two vectors whose correlation is the statistic: ranks, or rank residuals on z."""
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    if z is None:
        return rx, ry
    rz = stats.rankdata(z)
    return _residual(rx, rz), _residual(ry, rz)


def _orderings(n: int, rng: np.random.Generator) -> tuple[np.ndarray, str]:
    if n <= EXACT_LIMIT:
        return np.array(list(permutations(range(n)))), "exact"
    return np.array([rng.permutation(n) for _ in range(100_000)]), "monte-carlo"


def associate(
    x: np.ndarray, y: np.ndarray, z: np.ndarray | None = None, *, seed: int = 0
) -> Association:
    """Spearman of x with y, or partial Spearman given z, with interval and p-value."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    z = None if z is None else np.asarray(z, dtype=float)
    n = len(x)
    rng = np.random.default_rng(seed)
    a, b = _pair(x, y, z)
    rho = _corr(a, b)

    order, method = _orderings(n, rng)
    shuffled = a[order] - a.mean()
    centred = b - b.mean()
    scale = np.sqrt((shuffled[0] ** 2).sum() * (centred**2).sum())
    null = shuffled @ centred / scale if scale > 1e-12 else np.full(len(order), np.nan)
    p_value = float(np.mean(np.abs(null) >= abs(rho) - 1e-12)) if np.isfinite(rho) else np.nan

    boot = []
    for _ in range(DRAWS):
        rows = rng.integers(0, n, n)
        value = _corr(*_pair(x[rows], y[rows], None if z is None else z[rows]))
        if np.isfinite(value):
            boot.append(value)
    low, high = np.percentile(boot, [2.5, 97.5]) if boot else (np.nan, np.nan)
    return Association(n, rho, float(low), float(high), p_value, method, len(boot))
