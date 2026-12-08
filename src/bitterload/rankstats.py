"""Within-study rank association for small n: Spearman and partial Spearman with intervals.

Studies hold about ten treatments, so every estimate carries a bootstrap percentile interval
over rows and a permutation p-value over all n! orderings up to EXACT_LIMIT rows (Monte Carlo
above). Values equal to SIGNIFICANT_DIGITS significant digits rank as ties, so floating-point
noise cannot order treatments that are the same.

The partial Spearman given z is the correlation of rank residuals after a linear fit on z's
ranks. Its p-value is approximate whatever the number of orderings: no permutation is exact
under a nuisance effect of z. Freedman-Lane (permute y's reduced-model residuals, refit) is the
default; Kennedy (permute x's residuals, y fixed) is kept for comparison. Their sizes at n = 9
and 11 are simulated in analysis/design/partial_spearman_size.py.

A missing value in any input makes the result explicitly not computable.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations

import numpy as np
from scipy import stats

SIGNIFICANT_DIGITS = 12
EXACT_LIMIT = 9
MONTE_CARLO_ORDERINGS = 100_000
DRAWS = 10_000
PARTIAL_METHODS = ("freedman-lane", "kennedy")


@dataclass(frozen=True)
class Association:
    n: int
    rho: float
    low: float  # bootstrap percentile interval
    high: float
    p_value: float  # two-sided permutation p-value
    p_method: str
    bootstrap_valid: int  # resamples with a defined statistic
    missing: int = 0
    note: str = ""


def ranks(values: np.ndarray) -> np.ndarray:
    """Average ranks after rounding to SIGNIFICANT_DIGITS significant digits."""
    rounded = np.array([float(f"{v:.{SIGNIFICANT_DIGITS}g}") for v in values])
    return stats.rankdata(rounded)


@lru_cache(maxsize=4)
def _all_orderings(n: int) -> np.ndarray:
    return np.array(list(permutations(range(n))))


def orderings(n: int, rng: np.random.Generator, count: int = MONTE_CARLO_ORDERINGS) -> np.ndarray:
    """Every ordering of n rows up to EXACT_LIMIT, else `count` random ones."""
    if n <= EXACT_LIMIT:
        return _all_orderings(n)
    return np.array([rng.permutation(n) for _ in range(count)])


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    scale = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / scale) if scale > 1e-12 else float("nan")


def _residual_maker(control: np.ndarray) -> np.ndarray:
    """M with M @ v the residual of v after a least-squares fit on [1, control]."""
    design = np.column_stack([np.ones_like(control), control])
    return np.eye(len(control)) - design @ np.linalg.pinv(design)


def _rows_corr(rows: np.ndarray, fixed: np.ndarray) -> np.ndarray:
    """Correlation of each row of a matrix with a fixed vector."""
    rows = rows - rows.mean(axis=1, keepdims=True)
    fixed = fixed - fixed.mean()
    scale = np.sqrt((rows**2).sum(axis=1) * (fixed**2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(scale > 1e-12, rows @ fixed / scale, np.nan)


def _p_value(null: np.ndarray, observed: float) -> float:
    if not np.isfinite(observed):
        return float("nan")
    return float(np.mean(np.abs(null) >= abs(observed) - 1e-12))


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return _corr(ranks(x), ranks(y))


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    residual = _residual_maker(ranks(z))
    return _corr(residual @ ranks(x), residual @ ranks(y))


def spearman_p(x: np.ndarray, y: np.ndarray, order: np.ndarray) -> float:
    """Two-sided p over the given orderings of x against y."""
    rx, ry = ranks(x), ranks(y)
    return _p_value(_rows_corr(rx[order], ry), _corr(rx, ry))


def partial_p(x: np.ndarray, y: np.ndarray, z: np.ndarray, order: np.ndarray, method: str) -> float:
    """Two-sided p of the partial Spearman over the given orderings, by either scheme."""
    residual = _residual_maker(ranks(z))
    ex, ey = residual @ ranks(x), residual @ ranks(y)
    observed = _corr(ex, ey)
    if method == "freedman-lane":
        # y* = fitted + permuted reduced-model residuals; refitting on z leaves M @ e[order].
        null = _rows_corr(ey[order] @ residual, ex)
    elif method == "kennedy":
        null = _rows_corr(ex[order], ey)
    else:
        raise ValueError(f"partial method '{method}' is not one of {PARTIAL_METHODS}")
    return _p_value(null, observed)


def associate(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray | None = None,
    *,
    seed: int = 0,
    partial_method: str = "freedman-lane",
) -> Association:
    """Spearman of x with y, or partial Spearman given z, with interval and p-value."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    z = None if z is None else np.asarray(z, dtype=float)
    n = len(x)
    present = np.isfinite(x) & np.isfinite(y) & (np.isfinite(z) if z is not None else True)
    missing = int(n - present.sum())
    if missing:
        nan = float("nan")
        return Association(
            n, nan, nan, nan, nan, "", 0, missing, f"not computable: {missing} missing"
        )

    rng = np.random.default_rng(seed)
    order = orderings(n, rng)
    enumeration = "exact enumeration" if n <= EXACT_LIMIT else f"{len(order)} random orderings"
    if z is None:
        rho = spearman(x, y)
        p_value = spearman_p(x, y, order)
        p_method = f"permutation, {enumeration}"
    else:
        rho = partial_spearman(x, y, z)
        p_value = partial_p(x, y, z, order, partial_method)
        p_method = f"approximate: {partial_method} permutation, {enumeration}"

    boot = []
    for _ in range(DRAWS):
        rows = rng.integers(0, n, n)
        value = (
            spearman(x[rows], y[rows]) if z is None else partial_spearman(x[rows], y[rows], z[rows])
        )
        if np.isfinite(value):
            boot.append(value)
    low, high = np.percentile(boot, [2.5, 97.5]) if boot else (np.nan, np.nan)
    if np.isfinite(rho):
        note = ""
    elif z is None:
        note = "constant across rows"
    else:
        note = "undefined: x or y is a linear function of z's ranks"
    return Association(n, rho, float(low), float(high), p_value, p_method, len(boot), 0, note)
