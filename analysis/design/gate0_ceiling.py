"""Gate 0: (1) how much held-out Spearman a length-only predictor gets for free;
(2) noise ceiling from inter-lab threshold scatter."""
import numpy as np
from scipy.stats import spearmanr
rng = np.random.default_rng(1)
mu = {2: np.log10(14000), 3: np.log10(6300), 4: np.log10(330)}  # group means quoted in the plan (umol/L)
for mix in [(0.35, 0.25, 0.40), (0.2, 0.2, 0.6)]:
    for sd_within in (0.4, 0.6, 0.8):
        for n in (30, 60):
            rs = []
            for _ in range(5000):
                g = rng.choice([2, 3, 4], size=n, p=mix)
                y = np.array([mu[k] for k in g]) + sd_within * rng.standard_normal(n)
                rs.append(spearmanr(-g, -y)[0])  # length-only prediction: longer => lower threshold
            rs = np.array(rs)
            print(f"mix(di,tri,4+)={mix} sd_within_group={sd_within} n={n}: length-only held-out Spearman median={np.median(rs):.2f} "
                  f"[2.5%={np.quantile(rs,0.025):.2f}], P(>=0.4)={np.mean(rs>=0.4):.2f}")
print()
for s_true in (0.5, 0.7, 1.0):
    for s_lab in (0.3, 0.5, 0.7):
        print(f"sd_true(log10T)={s_true} sd_interlab={s_lab}: Pearson ceiling={np.sqrt(s_true**2/(s_true**2+s_lab**2)):.2f}")
