"""Per-chain against shared exposure: how different the peptidomes are on pea and soy.

Per-chain allocation gives every chain the target DH (Phase 1); shared allocation solves one
exposure for the whole mixture, so chains rich in good sites are cut more. Both reach the same
total bonds. For each enzyme and DH, under the rule weights (Phase 1 specificity) and the
phase3 weights:
  spread   range of the chains' bond fraction reached, over the target (0 for per-chain)
  TVD      total variation distance between the two molar peptide distributions (0 = same,
           1 = disjoint), and the same with mass weights
  length   molar mean peptide length, per-chain -> shared
  scored   molar share of peptides with 2-25 residues (the length thresholds' range)
  load     length-only bitter load sum_dot at 25 g/L protein (kuhfeld2023 primary bands)

    uv run python analysis/phase3/allocation_compare.py
"""

from dataclasses import replace

import numpy as np
import pandas as pd

from bitterload import baselines, chem, digest, enzymes, parameters, substrate
from bitterload.engine import Engine

H_TOT = 7.8
PROTEIN_G_PER_L = 25.0
preparations = enzymes.load()
bands = baselines.length_thresholds("primary")
chains = {name: substrate.build(name) for name in ("pea", "soy")}
presets = {"rule": parameters.preset("phase1"), "phase3": parameters.preset("phase3")}


def stats(peptidome: pd.DataFrame) -> dict[str, float]:
    sim = peptidome[peptidome["origin"] == "simulated"]
    lengths = sim["peptide"].str.len().to_numpy()
    umol = sim["umol_per_g_protein"].to_numpy()
    load = baselines.length_bitter_load(peptidome, bands, PROTEIN_G_PER_L)
    return {
        "length": float((lengths * umol).sum() / umol.sum()),
        "scored": float(umol[(lengths >= 2) & (lengths <= 25)].sum() / umol.sum()),
        "load": load["sum_dot"],
    }


def tvd(a: pd.DataFrame, b: pd.DataFrame, mass: bool) -> float:
    def weights(frame: pd.DataFrame) -> pd.Series:
        sim = frame[frame["origin"] == "simulated"].set_index("peptide")["umol_per_g_protein"]
        if mass:
            sim = sim * chem.peptide_masses(pd.Series(sim.index))
        return sim / sim.sum()

    wa, wb = weights(a), weights(b)
    union = wa.index.union(wb.index)
    return 0.5 * float(
        np.abs(wa.reindex(union, fill_value=0) - wb.reindex(union, fill_value=0)).sum()
    )


print(
    f"{'weights':7s} {'substrate':9s} {'enzyme':12s} {'DH':>3s} {'spread':>7s} {'TVD mol':>8s} "
    f"{'TVD mass':>8s} {'length':>15s} {'scored':>15s} {'load':>17s}"
)
for weights, base in presets.items():
    for name, picked in chains.items():
        for key in ("trypsin", "alcalase", "neutrase", "pepsin"):
            for dh in (5.0, 12.0):
                spec = digest.DigestSpec(name, key, dh, H_TOT)
                runs = {
                    allocation: Engine(replace(base, allocation=allocation)).run(
                        spec, picked, preparations[key]
                    )
                    for allocation in ("per-chain", "shared")
                }
                d = runs["shared"].diagnostics
                live = d[d["status"] != "native"]
                ratio = live["bond_fraction_reached"] / live["bond_fraction_target"]
                saturated = (d["status"] == "saturated").any() or (
                    runs["per-chain"].diagnostics["status"] == "saturated"
                ).any()
                a, b = stats(runs["per-chain"].peptidome), stats(runs["shared"].peptidome)
                print(
                    f"{weights:7s} {name:9s} {key:12s} {dh:3.0f} "
                    f"{ratio.min():.2f}-{ratio.max():.2f} "
                    f"{tvd(runs['per-chain'].peptidome, runs['shared'].peptidome, False):8.3f} "
                    f"{tvd(runs['per-chain'].peptidome, runs['shared'].peptidome, True):8.3f} "
                    f"{a['length']:6.1f} -> {b['length']:6.1f} "
                    f"{a['scored']:6.3f} -> {b['scored']:6.3f} "
                    f"{a['load']:7.2f} -> {b['load']:7.2f}"
                    f"{'  (saturated)' if saturated else ''}"
                )
