"""The nulls do what they claim, on soy with the phase3 preset.

  random cleavage    every bond is a site and per-chain p equals the bond fraction target
  shuffled substrate each chain keeps its composition; the same seed gives the same shuffle
                     and the same peptidome, another seed another one
  length-matched     each molecule keeps its pieces' lengths (so its cuts and DH), with the
                     pieces in random order: the molar length distribution matches the exact
                     model's, the peptides do not, and fragment starts spread along the chain
Exact against Monte Carlo agreement of the random-cleavage null is in xcheck_exact_mc.py.

    uv run python analysis/phase3/xcheck_nulls.py
"""

from collections import Counter
from dataclasses import replace

import numpy as np
import pandas as pd

from bitterload import digest, enzymes, nulls, parameters, ruledigest, substrate
from bitterload.engine import Engine

H_TOT = 7.8
preparations = enzymes.load()
soy = substrate.build("soy")
p3 = parameters.preset("phase3")

spec = digest.DigestSpec("soy", "trypsin", 8.0, H_TOT)
random = nulls.RandomCleavage(replace(p3, allocation="per-chain")).run(
    spec, soy, preparations["trypsin"]
)
d = random.diagnostics[random.diagnostics["status"] != "native"]
print(
    "random cleavage: sites == bonds on every chain:",
    bool((d["sites"] == d["bonds"]).all()),
    "| max |p_used - target|:",
    f"{(d['p_used'] - d['bond_fraction_target']).abs().max():.1e}",
)

first, again, other = (nulls.shuffled(soy, seed) for seed in (3, 3, 4))
same_composition = all(
    Counter(a.sequence) == Counter(b.sequence) and a.sequence != b.sequence
    for a, b in zip(soy, first, strict=True)
    if a.length > 3
)
print(
    "shuffled substrate: composition kept and order changed:",
    same_composition,
    "| same seed same chains:",
    [c.sequence for c in first] == [c.sequence for c in again],
    "| other seed differs:",
    [c.sequence for c in first] != [c.sequence for c in other],
)
base = Engine(p3)
a = nulls.ShuffledSubstrate(base, 3).run(spec, soy, preparations["trypsin"])
b = nulls.ShuffledSubstrate(base, 3).run(spec, soy, preparations["trypsin"])
print("shuffled substrate: same seed same peptidome:", a.peptidome.equals(b.peptidome))


def length_distribution(peptidome: pd.DataFrame) -> pd.Series:
    sim = peptidome[peptidome["origin"] == "simulated"]
    by_length = sim.groupby(sim["peptide"].str.len())["umol_per_g_protein"].sum()
    return by_length / by_length.sum()


for key in ("trypsin", "flavourzyme"):
    spec = digest.DigestSpec("soy", key, 8.0, H_TOT, replicates=2000, seed=9)
    exact = Engine(p3).run(spec, soy, preparations[key])
    sampled = Engine(p3, method="monte-carlo").run(spec, soy, preparations[key])
    matched = nulls.length_matched(p3).run(spec, soy, preparations[key])
    le, lm = length_distribution(exact.peptidome), length_distribution(matched.peptidome)
    union = le.index.union(lm.index)
    tvd_length = 0.5 * float(
        np.abs(le.reindex(union, fill_value=0) - lm.reindex(union, fill_value=0)).sum()
    )
    pe = exact.peptidome.set_index("peptide")["umol_per_g_protein"]
    pm = matched.peptidome.set_index("peptide")["umol_per_g_protein"]
    shared = pe.index.intersection(pm.index)
    overlap = float(np.minimum(pe[shared] / pe.sum(), pm[shared] / pm.sum()).sum())
    dh = {
        label: ruledigest.summary(result, H_TOT)["dh_reached_percent"]
        for label, result in (("null", matched), ("mc", sampled), ("exact", exact))
    }
    print(
        f"length-matched {key}: DH reached {dh['null']:.4f} (model MC {dh['mc']:.4f}, exact "
        f"{dh['exact']:.4f}); molar length-distribution TVD to the exact model "
        f"{tvd_length:.3f}; molar peptide overlap with the model {overlap:.3f}"
    )
