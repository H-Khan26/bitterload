"""Bitter load: hydrolysate-level aggregations of per-peptide dose over threshold (DoT).

DoT_i = c_i / T_i, with c_i the peptide's concentration as tasted and T_i its bitter threshold.
The sum is the primary objective. Mixture psychophysics does not guarantee additivity, so the
other aggregations are fixed here as the sensitivity set. Monotone transforms of the sum are
left out on purpose: they cannot change a rank correlation.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from bitterload import schema

PRIMARY = "sum_dot"

AGGREGATIONS: dict[str, Callable[[np.ndarray], float]] = {
    "sum_dot": lambda dot: float(dot.sum()),
    "sum_dot_suprathreshold": lambda dot: float(dot[dot >= 1.0].sum()),
    "max_dot": lambda dot: float(dot.max(initial=0.0)),
    "sum_log1p_dot": lambda dot: float(np.log1p(dot).sum()),
    "sum_sqrt_dot": lambda dot: float(np.sqrt(dot).sum()),
}


def dose_over_threshold(
    umol_per_g_protein: np.ndarray,
    log10_threshold_m: np.ndarray,
    *,
    protein_g_per_l: float,
    soluble_fraction: float = 1.0,
) -> np.ndarray:
    """DoT per peptide at the concentration a panel tastes.

    protein_g_per_l is the hydrolysate concentration in the tasting solution; soluble_fraction
    scales it when only the supernatant is tasted.
    """
    concentration_m = umol_per_g_protein * protein_g_per_l * soluble_fraction * 1e-6
    return concentration_m / np.power(10.0, log10_threshold_m)


def bitter_load(
    peptidome: pd.DataFrame,
    log10_threshold_m: pd.Series,
    *,
    protein_g_per_l: float,
    soluble_fraction: float = 1.0,
) -> pd.DataFrame:
    """Every aggregation for each (substrate, enzyme, dh_percent) condition.

    log10_threshold_m is indexed by peptide. Peptides without a threshold are left out of the
    load and reported as the molar fraction not scored, so missing coverage stays visible.
    """
    schema.validate(peptidome, schema.PEPTIDOME)
    rows = []
    for condition, group in peptidome.groupby(["substrate", "enzyme", "dh_percent"]):
        thresholds = group["peptide"].map(log10_threshold_m)
        scored = thresholds.notna().to_numpy()
        amounts = group["umol_per_g_protein"].to_numpy(dtype=float)
        dot = dose_over_threshold(
            amounts[scored],
            thresholds.to_numpy(dtype=float)[scored],
            protein_g_per_l=protein_g_per_l,
            soluble_fraction=soluble_fraction,
        )
        row = dict(zip(("substrate", "enzyme", "dh_percent"), condition, strict=True))
        row.update({name: aggregate(dot) for name, aggregate in AGGREGATIONS.items()})
        total = amounts.sum()
        row["molar_fraction_unscored"] = float(amounts[~scored].sum() / total) if total else 0.0
        rows.append(row)
    return pd.DataFrame(rows)
