"""End-to-end smoke test: featurise, inner-CV, fit and predict on the curated threshold tables.

THIS IS A SMOKE TEST, NOT THE AUDIT. The split is random over peptides, which is exactly the split
the Phase 2 audit does not score on: peptides from one study leak across a random split, so the
numbers below flatter every model and must not be read as held-out performance. The audit's
held-out-study splits and its statistics are a later work item. What this script shows is that the
pieces connect: a rung featurises, selects its hyperparameter in an inner loop, fits, and predicts.

Both curated tables record bitter peptides with a measured threshold, so neither carries a censored
row. The second half of the script therefore re-runs the same rungs with an artificial testing
ceiling imposed on the same table, purely to drive the censored code path end to end. The censoring
there is imposed by this script, not measured; it says nothing about those peptides.

    uv run python analysis/phase2/baseline_smoke.py
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split

from bitterload import heads, ladder, paths, predict

SEED = 20261215
CHEAP_RUNGS = ("baseline", "qvalue", "composition", "physchem", "physchem-kernel")


def xu_chung() -> pd.DataFrame:
    """log_inv_T_M is log10(1/T) with T in mol/L, so the log10 threshold is its negative."""
    table = pd.read_csv(paths.CURATED / "xu-chung2019" / "thresholds.csv", comment="#")
    return pd.DataFrame(
        {
            "peptide": table["seq"],
            "log10_threshold_m": -table["log_inv_T_M"].astype(float),
            "source": "xu-chung2019",
        }
    )


def rohrl() -> pd.DataFrame:
    table = pd.read_csv(paths.CURATED / "rohrl2026" / "thresholds.csv", comment="#")
    micromolar = table["bitter_threshold_umol_per_L"].astype(float)
    return pd.DataFrame(
        {
            "peptide": table["sequence"],
            "log10_threshold_m": np.log10(micromolar * 1e-6),
            "source": "rohrl2026",
        }
    )


labels = pd.concat([xu_chung(), rohrl()], ignore_index=True)
overlap = labels["peptide"].duplicated().sum()
print(f"{len(labels)} curated threshold rows, {overlap} peptide(s) in both tables")
print(labels.groupby("source")["log10_threshold_m"].describe()[["count", "mean", "min", "max"]])
print(
    f"\nlengths {labels['peptide'].str.len().min()}-{labels['peptide'].str.len().max()}, "
    f"0 censored rows: both tables report measured thresholds of bitter peptides\n"
)

peptides = labels["peptide"].tolist()
value = labels["log10_threshold_m"].to_numpy()
censored = np.zeros(len(labels), dtype=bool)

train_index, test_index = train_test_split(
    np.arange(len(labels)), test_size=0.25, random_state=SEED
)
print(f"random split (A SMOKE TEST SPLIT): {len(train_index)} train, {len(test_index)} test")
print(f"{'rung':22s} {'chosen':>28s} {'inner logL':>11s} {'test RMSE':>10s} {'test rho':>9s}")

spread = float(np.std(value[test_index]))
for name in CHEAP_RUNGS:
    rung = ladder.by_name(name)
    model, selection = ladder.fit_selected(
        rung,
        [peptides[i] for i in train_index],
        value[train_index],
        censored[train_index],
        splits=5,
        seed=SEED,
    )
    prediction = model.predict([peptides[i] for i in test_index])
    assert isinstance(prediction, predict.Prediction)
    assert prediction.log10_threshold_m.shape == (len(test_index),)
    assert (prediction.lower <= prediction.log10_threshold_m).all()
    assert (prediction.upper >= prediction.log10_threshold_m).all()
    assert prediction.in_domain.all()  # placeholder until the domain rule lands
    error = prediction.log10_threshold_m - value[test_index]
    rho = spearmanr(prediction.log10_threshold_m, value[test_index]).statistic
    chosen = ", ".join(f"{key}={value_:g}" for key, value_ in selection.parameters.items())
    print(
        f"{name:22s} {chosen:>28s} {selection.score:>11.3f} "
        f"{np.sqrt(np.mean(error**2)):>10.3f} {rho:>9.3f}"
    )
print(f"{'':22s} {'(the test set spread is ' + format(spread, '.3f') + ' log10 units)':>50s}")

# The ladder's own no-censoring rung must refuse a table where every row is censored.
print("\nthe observed-only rung refuses a fully censored table, as it should")
try:
    heads.CensoredLinear(use_censored=False).fit(peptides, value, np.ones(len(value), dtype=bool))
except ValueError as error:
    print(f"  ValueError: {error}")
else:
    raise AssertionError("fitting on no rows at all should have failed")

# An imposed ceiling, to drive the censored path end to end. NOT a measurement.
ceiling = float(np.quantile(value, 0.7))
imposed = value > ceiling
imposed_value = np.where(imposed, ceiling, value)
print(f"\nIMPOSED ceiling at {ceiling:.3f} log10 mol/L: {imposed.mean():.0%} of rows made censored")
print("(this censoring is invented by the script to exercise the code path, not measured)")
print(f"{'rung':22s} {'tobit logL':>11s} {'observed-only logL':>19s} {'sigma tobit':>12s}")
for name in ("baseline", "physchem"):
    rung = ladder.by_name(name)
    dropped = ladder.Rung(
        name=f"{name}-no-censoring",
        features=rung.features,
        head=rung.head,
        grid=rung.grid,
        use_censored=False,
    )
    scores = {}
    for label, candidate in (("tobit", rung), ("observed-only", dropped)):
        model, selection = ladder.fit_selected(
            candidate,
            [peptides[i] for i in train_index],
            imposed_value[train_index],
            imposed[train_index],
            splits=5,
            seed=SEED,
        )
        held_out = heads.mean_log_likelihood(
            model.location([peptides[i] for i in test_index]),
            imposed_value[test_index],
            imposed[test_index],
            model.sigma,
        )
        scores[label] = (held_out, model.sigma)
    print(
        f"{name:22s} {scores['tobit'][0]:>11.3f} {scores['observed-only'][0]:>19.3f}"
        f" {scores['tobit'][1]:>12.3f}"
    )

print("\nsmoke test complete: featurisers, inner selection, fit and predict all ran")
print("the numbers above come from a RANDOM split and are not held-out performance")
