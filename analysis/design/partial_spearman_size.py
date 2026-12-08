"""Size of the partial-Spearman permutation tests in bitterload.rankstats at n = 9 and 11.

Null: y depends on z only (y = 0.8 z + 0.6 e, so corr(y, z) = 0.8) and x tracks z with
correlation r_xz in {0, 0.8, 0.95}; x carries no information about y beyond z. For each setting,
SIMS studies are drawn and each is tested at nominal alpha = 0.05 by Freedman-Lane (permute the
reduced-model residuals of y on z, refit) and by Kennedy (permute x's residuals, y fixed), each
over ORDERINGS random orderings. Size is the share of studies with p <= 0.05; its Monte Carlo
standard error is about 0.0034 at SIMS = 4000.

    uv run python analysis/design/partial_spearman_size.py
"""

import numpy as np

from bitterload import rankstats

SIMS = 4000
ORDERINGS = 999
ALPHA = 0.05
rng = np.random.default_rng(20261208)

print(f"{SIMS} null studies per row, {ORDERINGS} random orderings each, nominal alpha {ALPHA}")
print(f"{'n':>3s} {'r_xz':>5s} {'Freedman-Lane':>14s} {'Kennedy':>8s}")
for n in (9, 11):
    for r_xz in (0.0, 0.8, 0.95):
        rejected = {method: 0 for method in rankstats.PARTIAL_METHODS}
        for _ in range(SIMS):
            z = rng.standard_normal(n)
            x = r_xz * z + np.sqrt(1 - r_xz**2) * rng.standard_normal(n)
            y = 0.8 * z + 0.6 * rng.standard_normal(n)
            # Identity first so the observed statistic is part of its own null.
            order = np.vstack([np.arange(n), *(rng.permutation(n) for _ in range(ORDERINGS))])
            for method in rankstats.PARTIAL_METHODS:
                rejected[method] += rankstats.partial_p(x, y, z, order, method) <= ALPHA
        print(
            f"{n:3d} {r_xz:5.2f} {rejected['freedman-lane'] / SIMS:14.4f} "
            f"{rejected['kennedy'] / SIMS:8.4f}"
        )
