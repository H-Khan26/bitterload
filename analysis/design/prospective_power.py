"""Power of a single prospective study: one-sided exact Spearman test at alpha=0.05, reliability 0.9."""
import numpy as np
import importlib.util, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate3_power import spearman_rows, gen_study, rng
for n in (4, 5, 6, 8, 10, 12):
    x = rng.standard_normal((200000, n)); y = rng.standard_normal((200000, n))
    crit = np.quantile(spearman_rows(x, y), 0.95)
    row = [f"n={n} crit_r={crit:.2f}"]
    for rho in (0.4, 0.6, 0.8):
        xx, yy = gen_study(50000, n, np.full(50000, rho), 0.9)
        row.append(f"rho={rho}: {np.mean(spearman_rows(xx, yy) > crit):.2f}")
    print(" | ".join(row))
