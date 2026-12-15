"""Censored-regression heads for the threshold ladder.

A non-bitter peptide is not a negative example: it is a peptide whose threshold is above the
highest concentration anyone tested, so it enters the likelihood as a right-censored observation.
Both heads maximise the same Tobit likelihood -- a Gaussian density for an observed threshold and
the Gaussian survival function for a censored one -- with the noise scale estimated alongside the
coefficients, and with an L2 penalty.

Both heads implement predict.ThresholdPredictor. The intervals they return are a placeholder:
`lower` and `upper` are the point prediction plus and minus 1.96 times the fitted noise scale,
which is a model-based Gaussian interval, NOT a calibrated conformal interval, and `in_domain` is
True everywhere. Conformal calibration and the domain rule are a later work item; nothing here
should be reported as coverage.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Self

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist, pdist
from scipy.special import erfcx, log_ndtr

from bitterload import features
from bitterload.predict import Prediction, ThresholdPredictor

LOG_SQRT_2PI = 0.5 * float(np.log(2.0 * np.pi))
SQRT_2 = float(np.sqrt(2.0))
SQRT_2_OVER_PI = float(np.sqrt(2.0 / np.pi))
INTERVAL_Z = 1.96  # placeholder Gaussian interval; replaced by conformal bounds later
# The noise scale is bounded away from zero: the optimiser's line search otherwise walks into
# sigma -> 0, where the likelihood of a censored row is a ratio of two underflowing numbers.
SIGMA_BOUNDS = (1e-3, 1e3)


def _mills_ratio(z: np.ndarray) -> np.ndarray:
    """phi(z) / (1 - Phi(z)), the right-censoring hazard, without catastrophic cancellation.

    Writing it as exp(log phi(z) - log Phi(-z)) subtracts two quantities of size z^2/2 to recover
    one of size log z, which loses every digit by z of about 1e6 and overflows past 1e9. The
    scaled complementary error function carries the same algebra with no cancellation at all.
    """
    return SQRT_2_OVER_PI / erfcx(z / SQRT_2)


def tobit_log_likelihood(
    mu: np.ndarray,
    observed_value: np.ndarray,
    censored: np.ndarray,
    log_sigma: float,
) -> tuple[float, np.ndarray, float]:
    """Total log-likelihood and its gradients with respect to mu and log sigma.

    observed_value[i] is the measured log10 threshold when censored[i] is False, and the highest
    concentration tested when it is True, in which case the true threshold is above it.
    """
    sigma = float(np.exp(log_sigma))
    z = (observed_value - mu) / sigma
    d_mu = np.zeros_like(mu)
    seen = ~censored
    total = float(np.sum(-log_sigma - 0.5 * z[seen] ** 2 - LOG_SQRT_2PI))
    d_mu[seen] = z[seen] / sigma
    d_log_sigma = float(np.sum(z[seen] ** 2 - 1.0))
    if censored.any():
        z_censored = z[censored]
        total += float(np.sum(log_ndtr(-z_censored)))
        hazard = _mills_ratio(z_censored)
        d_mu[censored] = hazard / sigma
        d_log_sigma += float(np.sum(hazard * z_censored))
    return total, d_mu, d_log_sigma


def mean_log_likelihood(
    mu: np.ndarray, observed_value: np.ndarray, censored: np.ndarray, sigma: float
) -> float:
    """Per-row Tobit log-likelihood, the score the inner cross-validation maximises."""
    total, _, _ = tobit_log_likelihood(mu, observed_value, censored, float(np.log(sigma)))
    return total / len(observed_value)


@dataclass
class _Standardiser:
    mean: np.ndarray = field(default_factory=lambda: np.zeros(0))
    scale: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def fit(self, values: np.ndarray) -> Self:
        self.mean = values.mean(axis=0)
        spread = values.std(axis=0)
        self.scale = np.where(spread > 1e-12, spread, 1.0)
        return self

    def apply(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.scale


def _select_rows(
    design: np.ndarray, value: np.ndarray, censored: np.ndarray, use_censored: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drop the censored rows when a head is asked to ignore censoring."""
    if use_censored:
        return design, value, censored
    keep = ~censored
    if not keep.any():
        raise ValueError("every training row is censored; a head ignoring censoring has no data")
    return design[keep], value[keep], censored[keep]


def _starting_sigma(value: np.ndarray) -> float:
    spread = float(np.std(value))
    return spread if spread > 1e-6 else 1.0


def _bounds(free: int) -> list[tuple[float | None, float | None]]:
    """Unbounded coefficients and intercept, with the noise scale held inside SIGMA_BOUNDS."""
    low, high = (float(np.log(edge)) for edge in SIGMA_BOUNDS)
    return [(None, None)] * free + [(low, high)]


@dataclass
class CensoredLinear:
    """Tobit linear model with a ridge penalty on the standardised features."""

    features: tuple[str, ...] = ("baseline",)
    alpha: float = 1.0
    use_censored: bool = True
    cache: bool = True
    name: str = ""
    coefficients: np.ndarray = field(default_factory=lambda: np.zeros(0), init=False)
    intercept: float = field(default=0.0, init=False)
    sigma: float = field(default=1.0, init=False)
    converged: bool = field(default=False, init=False)
    _scaler: _Standardiser = field(default_factory=_Standardiser, init=False)

    def __post_init__(self) -> None:
        if not self.name:
            censoring = "tobit" if self.use_censored else "observed-only"
            self.name = f"{'+'.join(self.features)}/ridge-{censoring}"

    def _design(self, peptides: Sequence[str]) -> np.ndarray:
        matrix = features.featurise_many(self.features, peptides, cache=self.cache)
        return matrix.values

    def fit_design(
        self, design: np.ndarray, log10_threshold_m: np.ndarray, censored: np.ndarray
    ) -> Self:
        """Fit from a feature matrix directly, which is what the verification scripts drive."""
        value = np.asarray(log10_threshold_m, dtype=float)
        flags = np.asarray(censored, dtype=bool)
        design, value, flags = _select_rows(design, value, flags, self.use_censored)
        self._scaler = _Standardiser().fit(design)
        scaled = self._scaler.apply(design)
        rows, columns = scaled.shape

        def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
            beta, intercept, log_sigma = theta[:columns], theta[columns], theta[columns + 1]
            mu = scaled @ beta + intercept
            total, d_mu, d_log_sigma = tobit_log_likelihood(mu, value, flags, float(log_sigma))
            penalty = self.alpha * float(beta @ beta)
            gradient = np.empty_like(theta)
            gradient[:columns] = -(scaled.T @ d_mu) / rows + 2.0 * self.alpha * beta
            gradient[columns] = -float(d_mu.sum()) / rows
            gradient[columns + 1] = -d_log_sigma / rows
            return -total / rows + penalty, gradient

        start = np.zeros(columns + 2)
        start[columns] = float(np.median(value))
        start[columns + 1] = float(np.log(_starting_sigma(value)))
        result = minimize(
            objective, start, jac=True, method="L-BFGS-B", bounds=_bounds(columns + 1)
        )
        self.coefficients = result.x[:columns]
        self.intercept = float(result.x[columns])
        self.sigma = float(np.exp(result.x[columns + 1]))
        self.converged = bool(result.success)
        return self

    def fit(
        self, peptides: Sequence[str], log10_threshold_m: np.ndarray, censored: np.ndarray
    ) -> Self:
        return self.fit_design(self._design(peptides), log10_threshold_m, censored)

    def slopes(self) -> np.ndarray:
        """Coefficients per original feature unit, undoing the internal standardisation."""
        return self.coefficients / self._scaler.scale

    def location_design(self, design: np.ndarray) -> np.ndarray:
        return self._scaler.apply(design) @ self.coefficients + self.intercept

    def location(self, peptides: Sequence[str]) -> np.ndarray:
        return self.location_design(self._design(peptides))

    def predict(self, peptides: Sequence[str]) -> Prediction:
        centre = self.location(peptides)
        return Prediction(
            log10_threshold_m=centre,
            lower=centre - INTERVAL_Z * self.sigma,
            upper=centre + INTERVAL_Z * self.sigma,
            in_domain=np.ones(len(peptides), dtype=bool),
        )


@dataclass
class CensoredKernelRidge:
    """Tobit kernel ridge: the same likelihood, with an RBF kernel for the non-linear rungs.

    The mean is K alpha + b and the penalty is alpha_penalty * alpha' K alpha, the representer form
    of a squared-norm penalty in the kernel's feature space. The kernel width defaults to the median
    pairwise distance of the standardised training features, scaled by `gamma_multiplier`.
    """

    features: tuple[str, ...] = ("baseline",)
    alpha: float = 1.0
    gamma_multiplier: float = 1.0
    use_censored: bool = True
    cache: bool = True
    name: str = ""
    dual: np.ndarray = field(default_factory=lambda: np.zeros(0), init=False)
    intercept: float = field(default=0.0, init=False)
    sigma: float = field(default=1.0, init=False)
    gamma: float = field(default=1.0, init=False)
    converged: bool = field(default=False, init=False)
    _scaler: _Standardiser = field(default_factory=_Standardiser, init=False)
    _train: np.ndarray = field(default_factory=lambda: np.zeros(0), init=False)

    def __post_init__(self) -> None:
        if not self.name:
            censoring = "tobit" if self.use_censored else "observed-only"
            self.name = f"{'+'.join(self.features)}/kernel-{censoring}"

    def _design(self, peptides: Sequence[str]) -> np.ndarray:
        return features.featurise_many(self.features, peptides, cache=self.cache).values

    def _kernel(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        return np.exp(-self.gamma * cdist(left, right, metric="sqeuclidean"))

    def fit_design(
        self, design: np.ndarray, log10_threshold_m: np.ndarray, censored: np.ndarray
    ) -> Self:
        """Fit from a feature matrix directly, which is what the verification scripts drive."""
        value = np.asarray(log10_threshold_m, dtype=float)
        flags = np.asarray(censored, dtype=bool)
        design, value, flags = _select_rows(design, value, flags, self.use_censored)
        self._scaler = _Standardiser().fit(design)
        self._train = self._scaler.apply(design)
        distances = pdist(self._train, metric="sqeuclidean")
        median = float(np.median(distances)) if distances.size else 1.0
        self.gamma = self.gamma_multiplier / max(median, 1e-9)
        kernel = self._kernel(self._train, self._train)
        rows = len(value)

        def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
            dual, intercept, log_sigma = theta[:rows], theta[rows], theta[rows + 1]
            weighted = kernel @ dual
            mu = weighted + intercept
            total, d_mu, d_log_sigma = tobit_log_likelihood(mu, value, flags, float(log_sigma))
            penalty = self.alpha * float(dual @ weighted)
            gradient = np.empty_like(theta)
            gradient[:rows] = -(kernel @ d_mu) / rows + 2.0 * self.alpha * weighted
            gradient[rows] = -float(d_mu.sum()) / rows
            gradient[rows + 1] = -d_log_sigma / rows
            return -total / rows + penalty, gradient

        start = np.zeros(rows + 2)
        start[rows] = float(np.median(value))
        start[rows + 1] = float(np.log(_starting_sigma(value)))
        result = minimize(objective, start, jac=True, method="L-BFGS-B", bounds=_bounds(rows + 1))
        self.dual = result.x[:rows]
        self.intercept = float(result.x[rows])
        self.sigma = float(np.exp(result.x[rows + 1]))
        self.converged = bool(result.success)
        return self

    def fit(
        self, peptides: Sequence[str], log10_threshold_m: np.ndarray, censored: np.ndarray
    ) -> Self:
        return self.fit_design(self._design(peptides), log10_threshold_m, censored)

    def location_design(self, design: np.ndarray) -> np.ndarray:
        scaled = self._scaler.apply(design)
        return self._kernel(scaled, self._train) @ self.dual + self.intercept

    def location(self, peptides: Sequence[str]) -> np.ndarray:
        return self.location_design(self._design(peptides))

    def predict(self, peptides: Sequence[str]) -> Prediction:
        centre = self.location(peptides)
        return Prediction(
            log10_threshold_m=centre,
            lower=centre - INTERVAL_Z * self.sigma,
            upper=centre + INTERVAL_Z * self.sigma,
            in_domain=np.ones(len(peptides), dtype=bool),
        )


def _protocol_conformance() -> tuple[ThresholdPredictor, ThresholdPredictor]:
    """Nothing calls this: mypy checks here that both heads still satisfy ThresholdPredictor."""
    return CensoredLinear(), CensoredKernelRidge()


HEADS: dict[str, Any] = {"ridge": CensoredLinear, "kernel": CensoredKernelRidge}


def build(
    head: str, features_used: Sequence[str], *, use_censored: bool = True, **parameters: float
) -> CensoredLinear | CensoredKernelRidge:
    """One head, ready to fit; `parameters` are the hyperparameters an inner loop selected."""
    if head not in HEADS:
        raise KeyError(f"unknown head '{head}'; known: {sorted(HEADS)}")
    maker = HEADS[head]
    built: CensoredLinear | CensoredKernelRidge = maker(
        features=tuple(features_used), use_censored=use_censored, **parameters
    )
    return built
