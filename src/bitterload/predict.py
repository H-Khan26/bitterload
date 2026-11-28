"""Threshold predictor contract: peptides in, log10 molar bitter thresholds with intervals out.

Every model in the Phase 2 ladder implements this, from the molecular-weight baseline to frozen
protein language model embeddings, so the audit and the bitter-load pipeline can swap them.
Non-bitter peptides enter training as right-censored observations, not as negatives.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, Self

import numpy as np

# Length strata used for every reported metric and for conformal calibration.
LENGTH_STRATA: tuple[tuple[int, int], ...] = ((2, 2), (3, 3), (4, 7), (8, 10_000))


def stratum(length: int) -> str:
    for low, high in LENGTH_STRATA:
        if low <= length <= high:
            return f"{low}" if low == high else (f"{low}-{high}" if high < 10_000 else f"{low}+")
    raise ValueError(f"no stratum for length {length}")


@dataclass(frozen=True)
class Prediction:
    log10_threshold_m: np.ndarray
    lower: np.ndarray  # interval bounds in log10 mol/L
    upper: np.ndarray
    in_domain: np.ndarray  # False where the peptide lies outside the training domain


class ThresholdPredictor(Protocol):
    name: str

    def fit(
        self,
        peptides: Sequence[str],
        log10_threshold_m: np.ndarray,
        censored: np.ndarray,
    ) -> Self:
        """censored[i] is True when peptide i was not bitter up to log10_threshold_m[i]."""
        ...

    def predict(self, peptides: Sequence[str]) -> Prediction: ...
