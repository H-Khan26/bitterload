"""Where inner selection lands in each rung's grid on the curated thresholds.

A rung whose chosen hyperparameter sits on an edge of its grid is not tuned, it is clipped, and a
clipped rung is not comparable with one that found an interior optimum. This re-runs the inner
loop over a deliberately wider grid and prints both picks, so an edge that matters shows up as a
gap between the two scores.

The labels are the two open curated tables, which carry no censored rows, so this says nothing
about the censored path and nothing about held-out performance: the inner loop is scored on inner
folds of a random split. It is a check on the grid, not on the models.

    uv run python analysis/phase2/grid_edges.py [rung ...]
"""

import sys

import numpy as np
import pandas as pd

from bitterload import features, ladder, paths

SEED = 20261215
WIDE_RIDGE = tuple(
    {"alpha": a} for a in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3, 1e4, 1e5, 1e6)
)
WIDE_KERNEL = tuple(
    {"alpha": a, "gamma_multiplier": g}
    for a in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3)
    for g in (2**-12, 2**-10, 2**-8, 2**-6, 2**-4, 2**-2, 1.0, 4.0, 16.0, 64.0)
)


def labels() -> pd.DataFrame:
    """Both open threshold tables as log10 mol/L."""
    xu = pd.read_csv(paths.CURATED / "xu-chung2019" / "thresholds.csv", comment="#")
    rohrl = pd.read_csv(paths.CURATED / "rohrl2026" / "thresholds.csv", comment="#")
    return pd.concat(
        [
            pd.DataFrame({"peptide": xu["seq"], "y": -xu["log_inv_T_M"].astype(float)}),
            pd.DataFrame(
                {
                    "peptide": rohrl["sequence"],
                    "y": np.log10(rohrl["bitter_threshold_umol_per_L"].astype(float) * 1e-6),
                }
            ),
        ],
        ignore_index=True,
    )


def edge(rung: ladder.Rung, chosen: dict[str, float]) -> str:
    """Which of the rung's grid axes the chosen point sits on the edge of."""
    on = []
    for key, value in chosen.items():
        axis = sorted({entry[key] for entry in rung.grid})
        if len(axis) > 1 and value in (axis[0], axis[-1]):
            on.append(f"{key}@{'low' if value == axis[0] else 'high'}")
    return ",".join(on)


table = labels()
peptides = table["peptide"].tolist()
value = table["y"].to_numpy()
censored = np.zeros(len(value), dtype=bool)
print(
    f"{len(value)} curated rows, {len(set(peptides))} distinct peptides, "
    f"lengths {min(map(len, peptides))}-{max(map(len, peptides))}, no censored rows"
)

print(
    f"\n{'rung':22s} {'dim':>5s} {'shipped pick':>26s} {'score':>10s} "
    f"{'wide pick':>26s} {'score':>10s}  edge"
)
for name in sys.argv[1:] or [rung.name for rung in ladder.DEFAULT_LADDER]:
    rung = ladder.by_name(name)
    width = sum(features.get(f).dimension for f in rung.features)
    wide = WIDE_KERNEL if rung.head == "kernel" else WIDE_RIDGE
    shipped = ladder.inner_select(rung, peptides, value, censored, splits=5, seed=SEED)
    reference = ladder.inner_select(
        ladder.Rung(
            name=f"{name}-wide",
            features=rung.features,
            head=rung.head,
            grid=wide,
            use_censored=rung.use_censored,
        ),
        peptides,
        value,
        censored,
        splits=5,
        seed=SEED,
    )
    as_text = ", ".join(f"{k}={v:g}" for k, v in shipped.parameters.items())
    wide_text = ", ".join(f"{k}={v:g}" for k, v in reference.parameters.items())
    print(
        f"{name:22s} {width:5d} {as_text:>26s} {shipped.score:10.4f} "
        f"{wide_text:>26s} {reference.score:10.4f}  {edge(rung, shipped.parameters) or '-'}"
    )
    sys.stdout.flush()

print("\nA gap between the two scores is the cost of the shipped grid's edge for that rung.")
