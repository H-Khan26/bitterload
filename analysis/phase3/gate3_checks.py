"""Cross-checks of the Gate 3 statistics (src/bitterload/gate3.py) against independent code.

1. Jensen-Shannon divergence against scipy.spatial.distance.jensenshannon (base 2, squared).
2. Wasserstein-1 on lengths against scipy.stats.wasserstein_distance with weights.
3. A bootstrap resample that keeps every unit once reproduces the point statistic.
4. Potato observed sites against peptidome.enzyme_cuts / cut_sites (substrate proteins): every
   site gate3 keeps is an enzyme-cut site there, and the weights agree.
5. The simulated window against peptidome.filter_detectable on the engine's own peptidome: the
   same molar abundance survives.
6. Molar sets: the summed observed site weight equals the summed weight of peptide ends that
   are not chain termini.

    uv run python analysis/phase3/gate3_checks.py
"""

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance

from bitterload import digest, enzymes, gate3, parameters, peptidome, substrate
from bitterload.engine import Engine

rng = np.random.default_rng(7)

# 1. JSD
worst = 0.0
for _ in range(200):
    p, q = rng.dirichlet(np.ones(20) * 0.3), rng.dirichlet(np.ones(20) * 0.3)
    p[rng.integers(20)] = 0.0
    worst = max(worst, abs(gate3.jsd_rows(p, q)[0] - jensenshannon(p, q, base=2) ** 2))
print(f"1. JSD against scipy: max |difference| {worst:.1e}")

# 2. W1
worst = 0.0
for _ in range(200):
    a, b = rng.integers(2, 60, 30), rng.integers(2, 60, 40)
    wa, wb = rng.random(30), rng.random(40)
    ha = np.bincount(a, weights=wa, minlength=61)
    hb = np.bincount(b, weights=wb, minlength=61)
    mine = gate3.w1_rows(ha, hb)[0]
    worst = max(worst, abs(mine - wasserstein_distance(a, b, wa, wb)))
print(f"2. W1 against scipy: max |difference| {worst:.1e}")

# 3. identity resample
samples = gate3.all_samples()
p3 = parameters.preset("phase3")
for sample_id in ("Trypsin_3", "wpi1_ph7_dh3", "pepsin-ph1-r1-t600"):
    sample = samples[sample_id]
    result = gate3.evaluate_sample(sample, p3, comparators=("model", "random-cleavage"))
    ones_sites = np.ones((1, result.observed.sites))
    ones_peptides = np.ones((1, result.observed.peptides))
    a = gate3.bootstrap_g3a(result.observed, result.simulated, ones_sites)
    b = gate3.bootstrap_g3b(result.observed, result.simulated, ones_peptides)
    gaps = [
        abs(a[n][0] - gate3.g3a(result.observed, result.simulated[n])) for n in result.simulated
    ] + [abs(b[n][0] - gate3.g3b(result.observed, result.simulated[n])) for n in result.simulated]
    print(f"3. {sample_id}: identity resample against point values, max gap {max(gaps):.1e}")

# 4. potato sites against the peptidome module
frame = peptidome.read(gate3.POTATO)
frame = frame[frame["leading_protein_in_substrate"]]
chains = substrate.build("potato")
for sample_id in ("Neutrase_3", "Alcalase_1"):
    group = frame[frame["sample"] == sample_id]
    reference = []
    for terminus in ("n_term", "c_term"):
        cuts = peptidome.enzyme_cuts(group, terminus)
        cuts = cuts.assign(intensity=group.loc[cuts.index, "intensity"])
        # Only peptides inside a mature chain enter gate3.
        inside = pd.Series(False, index=cuts.index)
        for chain in chains:
            rows = group.loc[cuts.index]
            inside |= (
                (rows["leading_protein"] == chain.accession)
                & (rows["start"] >= chain.start)
                & (rows["end"] <= chain.end)
            )
        reference.append(cuts[inside][["site", "intensity"]])
    ref = pd.concat(reference).groupby("site")["intensity"].sum()
    prof = gate3.observed_profile(samples[sample_id])
    start = {c.chain_id: c.start for c in chains}
    accession = {c.chain_id: c.accession for c in chains}
    mine = (
        pd.Series(
            prof.site_weights,
            index=[
                f"{accession[c]}:{start[c] + b}"
                for c, b in zip(prof.site_chain, prof.site_bond, strict=True)
            ],
        )
        .groupby(level=0)
        .sum()
    )
    union = ref.index.union(mine.index)
    gap = (ref.reindex(union, fill_value=0) - mine.reindex(union, fill_value=0)).abs().max()
    print(
        f"4. {sample_id}: sites gate3 {len(mine)}, peptidome module {len(ref)}, "
        f"in both {len(ref.index.intersection(mine.index))}, max weight gap {gap:.3g}"
    )

# 5. simulated window against filter_detectable
preparations = enzymes.load()
shares = substrate.mass_shares("potato")
sample = samples["Neutrase_1"]
spec = digest.DigestSpec("potato", "neutrase", sample.dh_percent, sample.h_tot)
whole = Engine(p3, shares=shares).run(spec, chains, preparations["neutrase"]).peptidome
kept = peptidome.filter_detectable(whole, peptidome.detectable(peptidome.load_config("pxd034139")))
sim = gate3.simulate(sample, p3, "model", shares=shares)
prof = gate3.simulated_profile(sample, sim)
print(
    f"5. Neutrase_1 model: filter_detectable keeps {kept['umol_per_g_protein'].sum():.6f} umol/g, "
    f"gate3 window keeps {prof.weights.sum():.6f}"
)

# 6. molar site weight bookkeeping
for sample_id in ("trypsin-blg-end", "wpi1_ph9_dh4.5", "pepsin-ph3-r1-t1800"):
    sample = samples[sample_id]
    f = sample.frame
    length = f["end"] - f["start"]
    inside = (length >= sample.window.min_length) & (length <= (sample.window.max_length or 10**9))
    expected = (f["weight"] * (f["n_cut"].astype(int) + f["c_cut"].astype(int)))[inside].sum()
    prof = gate3.observed_profile(sample)
    print(
        f"6. {sample_id}: summed site weight {prof.site_weights.sum():.4f}, "
        f"summed interior end weight {expected:.4f}"
    )
