"""Reachability, mass balance and determinism of the rule-level engine on meinlschmidt2016 (soy).

For every soy treatment of the study at its reported DH (h_tot 7.8), lists each (enzyme, chain)
where p > 1, checks peptide mass against 1 g plus water of hydrolysis and DH reached against the
target, then repeats one digest to confirm identical tables. Reads model inputs only.

    uv run python analysis/phase1/meinlschmidt_reach.py
"""

import pandas as pd

from bitterload import chem, corpus, digest, enzymes, ruledigest, substrate

H_TOT = 7.8
STUDY = "meinlschmidt2016"

chains = substrate.build("soy")
preparations = enzymes.load()
treatments = corpus.treatments()
treatments = treatments[
    (treatments["study_id"] == STUDY) & (treatments["enzyme_preparation"] != "none")
]

print(
    f"{'treatment':22s} {'preparation':14s} {'DH':>5s} {'reached':>8s} {'peptide g':>10s} "
    f"{'1 + water':>10s} {'max rel gap':>11s} {'saturated'}"
)
saturated_rows = []
for row in treatments.itertuples():
    preparation = enzymes.resolve(row.enzyme_preparation, preparations)
    if preparation is None or not preparation.simulable:
        print(
            f"{row.treatment_id:22s} {row.enzyme_preparation[:14]:14s} {row.dh_percent:5.1f} "
            f"not simulable (class {preparation.model_class if preparation else '?'})"
        )
        continue
    spec = digest.DigestSpec("soy", preparation.key, row.dh_percent, H_TOT)
    result = ruledigest.RuleDigester().run(spec, chains, preparation)
    totals = ruledigest.summary(result, H_TOT)
    d = result.diagnostics
    saturated = d[d["status"] == "saturated"]
    saturated_rows.append(saturated.assign(treatment_id=row.treatment_id))
    # Largest relative gap between simulated and target bond fraction over chains with p <= 1.
    cut = d[d["status"] == "cut"]
    gap = (
        (cut["bond_fraction_reached"] - cut["bond_fraction_target"]).abs()
        / cut["bond_fraction_target"]
    ).max()
    print(
        f"{row.treatment_id:22s} {preparation.key:14s} {row.dh_percent:5.1f} "
        f"{totals['dh_reached_percent']:8.2f} {totals['peptide_g_per_g_protein']:10.7f} "
        f"{1 + totals['water_g_per_g_protein']:10.7f} {gap:11.4f} {len(saturated)}"
    )

print("\n(enzyme, chain) pairs with p > 1, at the highest reported DH of each preparation:")
table = pd.concat(saturated_rows)
worst = table.sort_values("dh_percent").groupby(["enzyme", "chain_id"]).tail(1)
for r in worst.sort_values(["enzyme", "chain_id"]).itertuples():
    print(
        f"  {r.enzyme:14s} DH {r.dh_percent:5.1f}  {r.chain_id:16s} {r.protein_class:12s} "
        f"p = {r.p_raw:6.3f}  sites {r.sites:3d}/{r.bonds:3d}  "
        f"reached {r.bond_fraction_reached:.3f} of {r.bond_fraction_target:.3f}"
    )
mass = {c.chain_id: chem.peptide_mass(c.sequence, monoisotopic=False) for c in chains}
native = d[d["status"] == "native"]
print(
    f"native (undigested) share of protein mass: "
    f"{(native['umol_per_g_protein'] * 1e-6 * native['chain_id'].map(mass)).sum():.4f} g/g"
)

print("\nTrypsin at DH 10% (h_tot 7.8), glycinin chains:")
spec = digest.DigestSpec("soy", "trypsin", 10.0, H_TOT)
d = ruledigest.RuleDigester().run(spec, chains, preparations["trypsin"]).diagnostics
for r in d[d["protein_class"] == "glycinin"].itertuples():
    print(
        f"  {r.chain_id:16s} sites {r.sites:3d}/{r.bonds:3d}  target {r.bond_fraction_target:.4f}"
        f"  p = {r.p_raw:.3f}  {r.status}"
    )

for method in ruledigest.METHODS:
    print(f"\nDeterminism ({method}): alcalase DH 10.1, seed 0, run twice")
    spec = digest.DigestSpec("soy", "alcalase", 10.1, H_TOT)
    engine = ruledigest.RuleDigester(method=method)
    first = engine.run(spec, chains, preparations["alcalase"])
    second = engine.run(spec, chains, preparations["alcalase"])
    other = engine.run(
        digest.DigestSpec("soy", "alcalase", 10.1, H_TOT, seed=1), chains, preparations["alcalase"]
    )
    print(
        f"  peptidome identical: {first.peptidome.equals(second.peptidome)}, "
        f"diagnostics identical: {first.diagnostics.equals(second.diagnostics)}, "
        + (
            f"seed 1 differs as it should: {not first.peptidome.equals(other.peptidome)}"
            if method == "monte-carlo"
            else f"seed has no effect, as it should: {first.peptidome.equals(other.peptidome)}"
        )
    )
