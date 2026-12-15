"""Does the censored fit recover coefficients that a fit ignoring censoring gets wrong?

A design matrix with known coefficients and a known noise scale, then a right-censoring ceiling
drawn per row: a peptide whose true log10 threshold sits above its ceiling is recorded as "not
bitter up to the ceiling". Three fits of the same data:

  tobit           every row, censored ones entering through the survival function
  observed-only   censored rows dropped, which is what `use_censored=False` does
  naive           censored rows kept but read as if the ceiling were the measurement

Bias is a property of the estimator, not of one dataset, so the comparison is averaged over
REPLICATES independent draws: the mean estimate of a consistent estimator sits on the true
coefficient, a biased one sits off it in the same direction every time. The gradient of the
likelihood is checked against finite differences as well, since every fit here depends on it.

    uv run python analysis/phase2/synthetic_recovery.py
"""

import numpy as np
from scipy.optimize import approx_fprime

from bitterload import heads

RNG = np.random.default_rng(20261215)
ROWS, COLUMNS = 600, 6
REPLICATES = 40
TRUE_BETA = np.array([1.4, -0.9, 0.0, 0.55, -0.25, 0.8])
TRUE_INTERCEPT = -2.6  # a plausible log10 mol/L threshold level
TRUE_SIGMA = 0.45
CEILING_SHIFT = 0.2  # places the testing ceiling just above the mean threshold
ALPHA = 1e-6  # the penalty is nearly off, so each fit is a maximum-likelihood check
NON_ZERO = TRUE_BETA != 0.0


def draw() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One dataset: design, the value recorded for each row, and its censoring flag."""
    design = RNG.standard_normal((ROWS, COLUMNS))
    truth = TRUE_INTERCEPT + design @ TRUE_BETA + TRUE_SIGMA * RNG.standard_normal(ROWS)
    ceiling = TRUE_INTERCEPT + CEILING_SHIFT + RNG.uniform(-0.6, 1.2, ROWS)
    censored = truth > ceiling
    return design, np.where(censored, ceiling, truth), censored


def fits(
    design: np.ndarray, value: np.ndarray, censored: np.ndarray
) -> dict[str, heads.CensoredLinear]:
    no_censoring = np.zeros(len(value), dtype=bool)
    return {
        "tobit": heads.CensoredLinear(alpha=ALPHA).fit_design(design, value, censored),
        "observed-only": heads.CensoredLinear(alpha=ALPHA, use_censored=False).fit_design(
            design, value, censored
        ),
        "naive": heads.CensoredLinear(alpha=ALPHA).fit_design(design, value, no_censoring),
    }


def vector(values: np.ndarray) -> str:
    return "[" + " ".join(f"{value:6.3f}" for value in values) + "]"


print(f"true beta = {vector(TRUE_BETA)}")
print(f"true intercept = {TRUE_INTERCEPT}, true sigma = {TRUE_SIGMA}")
print(f"{REPLICATES} replicates of {ROWS} rows and {COLUMNS} features\n")

estimates: dict[str, list[np.ndarray]] = {name: [] for name in ("tobit", "observed-only", "naive")}
sigmas: dict[str, list[float]] = {name: [] for name in estimates}
rates = []
for _replicate in range(REPLICATES):
    design, value, censored = draw()
    rates.append(float(censored.mean()))
    for name, model in fits(design, value, censored).items():
        estimates[name].append(model.slopes())
        sigmas[name].append(model.sigma)

print(f"right-censored rows: mean {np.mean(rates):.1%} (range {min(rates):.1%}-{max(rates):.1%})\n")
print(f"{'fit':15s} {'mean beta-hat':>48s}  {'mean|bias|':>10s} {'shrinkage':>10s} {'sigma':>7s}")
summary = {}
for name, replicate_betas in estimates.items():
    mean_beta = np.mean(replicate_betas, axis=0)
    bias = mean_beta - TRUE_BETA
    shrinkage = float(np.mean(mean_beta[NON_ZERO] / TRUE_BETA[NON_ZERO]))
    summary[name] = (float(np.abs(bias).mean()), shrinkage, float(np.mean(sigmas[name])))
    print(
        f"{name:15s} {vector(mean_beta):>48s}"
        f"  {np.abs(bias).mean():>10.4f} {shrinkage:>10.3f} {np.mean(sigmas[name]):>7.3f}"
    )
print("\nshrinkage is the mean ratio of estimate to truth over the five non-zero coefficients:")
print("1.000 is unbiased, below 1.000 is attenuation towards zero.")

tobit_bias, tobit_shrinkage, tobit_sigma = summary["tobit"]
dropped_bias, dropped_shrinkage, _ = summary["observed-only"]
naive_bias, naive_shrinkage, naive_sigma = summary["naive"]
assert tobit_bias < 0.02, f"the censored fit is biased: mean|bias| {tobit_bias:.4f}"
assert abs(tobit_shrinkage - 1.0) < 0.02, f"the censored fit shrinks: {tobit_shrinkage:.3f}"
assert abs(tobit_sigma - TRUE_SIGMA) < 0.02, f"noise scale off: {tobit_sigma:.3f}"
assert dropped_shrinkage < 0.97, (
    f"dropping censored rows showed no attenuation: {dropped_shrinkage}"
)
assert naive_shrinkage < 0.70, (
    f"reading the ceiling as a value showed too little bias: {naive_shrinkage}"
)
assert naive_sigma > TRUE_SIGMA * 1.2, "the naive fit should also over-state the noise scale"
assert dropped_bias > 2 * tobit_bias and naive_bias > 5 * tobit_bias

# How the two wrong answers degrade as the testing ceiling comes down over the thresholds.
print("\nceiling shift   censored   shrinkage tobit   shrinkage observed-only   shrinkage naive")
for shift in (1.5, 0.8, 0.2, -0.4, -1.0):
    per_fit: dict[str, list[np.ndarray]] = {name: [] for name in estimates}
    observed_rates = []
    for _replicate in range(10):
        design = RNG.standard_normal((ROWS, COLUMNS))
        truth = TRUE_INTERCEPT + design @ TRUE_BETA + TRUE_SIGMA * RNG.standard_normal(ROWS)
        ceiling = TRUE_INTERCEPT + shift + RNG.uniform(-0.6, 1.2, ROWS)
        censored = truth > ceiling
        if censored.all() or not censored.any():
            continue
        observed_rates.append(float(censored.mean()))
        value = np.where(censored, ceiling, truth)
        for name, model in fits(design, value, censored).items():
            per_fit[name].append(model.slopes())
    ratios = {
        name: float(np.mean(np.mean(rows, axis=0)[NON_ZERO] / TRUE_BETA[NON_ZERO]))
        for name, rows in per_fit.items()
    }
    print(
        f"{shift:>13.1f}   {np.mean(observed_rates):>8.1%}   {ratios['tobit']:>15.3f}"
        f"   {ratios['observed-only']:>23.3f}   {ratios['naive']:>16.3f}"
    )

# Analytic gradient against finite differences, at a point away from the optimum.
print("\ngradient check against finite differences")
design, value, censored = draw()
probe_mu = design @ TRUE_BETA * 0.7 + TRUE_INTERCEPT + 0.3
probe_log_sigma = float(np.log(0.6))


def negative(theta: np.ndarray) -> float:
    total, _, _ = heads.tobit_log_likelihood(
        probe_mu + theta[0], value, censored, probe_log_sigma + theta[1]
    )
    return -total


_, d_mu, d_log_sigma = heads.tobit_log_likelihood(probe_mu, value, censored, probe_log_sigma)
analytic = np.array([-d_mu.sum(), -d_log_sigma])
numeric = approx_fprime(np.zeros(2), negative, 1e-6)
print(f"  analytic = {np.array2string(analytic, precision=5)}")
print(f"  numeric  = {np.array2string(numeric, precision=5)}")
print(
    f"  max relative difference = {np.abs(analytic - numeric).max() / np.abs(analytic).max():.2e}"
)
assert np.allclose(analytic, numeric, rtol=1e-4), "the Tobit gradient disagrees with finite diffs"

# The kernel head on the same likelihood, recovering a mean the linear head cannot reach.
print("\nkernel head against the linear head on a non-linear truth")
design = RNG.standard_normal((ROWS, COLUMNS))
clean = TRUE_INTERCEPT + 1.2 * np.sin(design[:, 0] * 2.0) + 0.8 * design[:, 1] ** 2
curved = clean + TRUE_SIGMA * RNG.standard_normal(ROWS)
curved_ceiling = TRUE_INTERCEPT + RNG.uniform(0.4, 2.2, ROWS)
curved_censored = curved > curved_ceiling
curved_value = np.where(curved_censored, curved_ceiling, curved)
print(f"  {curved_censored.mean():.1%} right-censored")
for label, model in (
    ("linear", heads.CensoredLinear(alpha=1e-3)),
    ("kernel", heads.CensoredKernelRidge(alpha=1e-3, gamma_multiplier=1.0)),
):
    fitted = model.fit_design(design, curved_value, curved_censored)
    residual = fitted.location_design(design) - clean
    print(
        f"  {label:7s} RMSE against the noiseless mean = {np.sqrt(np.mean(residual**2)):.4f}"
        f"  sigma-hat={fitted.sigma:.4f}  converged={fitted.converged}"
    )
print("\nall synthetic recovery assertions passed")
