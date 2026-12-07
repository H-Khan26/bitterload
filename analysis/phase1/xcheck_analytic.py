"""Analytic cross-check of both engine methods against the independent-site formula.

With every site cut independently with probability p, a fragment bounded by two sites with k
uncut sites inside has expected yield p^2 (1-p)^k per chain copy; a terminal fragment has one p
factor and the intact chain (1-p)^n. For alcalase on glycinin A1a at the p implied by DH 10%
(h_tot 7.8): the engine's exact method must match a pure-Python evaluation of the formula, and
Monte Carlo averages must converge to it. Then, for soy + alcalase at DH 10%, the size of the
exact table, its mass balance and bond fractions, and the mass held by low-yield fragments.

    uv run python analysis/phase1/xcheck_analytic.py
"""

import numpy as np

from bitterload import chem, cleavage, digest, enzymes, ruledigest, substrate

ENZYME, CHAIN_ID, DH, H_TOT = "alcalase", "P04776:20-306", 10.0, 7.8
FLOOR = 0.01  # relative deviation is reported for fragments expected at least this often

chain = next(c for c in substrate.build("soy") if c.chain_id == CHAIN_ID)
sites = cleavage.sites(chain.sequence, cleavage.endopeptidases(enzymes.load()[ENZYME]))
fraction = digest.cleaved_bond_fraction(DH, H_TOT, chem.bonds_per_gram(chain.sequence))
p = digest.site_probability(fraction, chain.length - 1, len(sites))
print(f"{ENZYME} on {CHAIN_ID}: {len(sites)} sites of {chain.length - 1} bonds, p = {p:.4f}")

# Every fragment the sites allow, with its analytic yield.
bounds = [-1, *sites, chain.length - 1]  # bond before the first residue and after the last
expected = {}
for i in range(len(bounds)):
    for j in range(i + 1, len(bounds)):
        cut_ends = int(i > 0) + int(j < len(bounds) - 1)
        expected[(bounds[i] + 1, bounds[j] + 1)] = p**cut_ends * (1 - p) ** (j - i - 1)
print(
    f"{len(expected)} possible fragments; analytic total {sum(expected.values()):.4f} "
    f"= 1 + p * sites = {1 + p * len(sites):.4f}"
)

exact = ruledigest.expected_chain(chain.length, sites, p).spans
assert set(exact) == {s for s, y in expected.items() if y > 0}
gap = max(abs(exact[s] - y) for s, y in expected.items() if y > 0)
print(f"engine exact method vs formula: {len(exact)} spans, max |difference| {gap:.2e}")

frequent = [span for span, y in expected.items() if y >= FLOOR]
print(f"{len(frequent)} fragments expected >= {FLOOR} per chain copy\n")
# A positional fragment occurs at most once per molecule, so its count over R molecules is
# binomial and z = (mean - y) / sqrt(y (1 - y) / R) should look standard normal.
print(
    f"{'replicates':>10s} {'max rel dev (>= floor)':>23s} {'median rel dev':>15s} "
    f"{'max abs dev (all)':>18s} {'max |z| (>= floor)':>19s} {'cuts/molecule':>14s} "
    f"{'expected':>9s}"
)
for replicates in (200, 2_000, 20_000, 200_000):
    result = ruledigest.digest_chain(
        chain.length, sites, p, replicates, ruledigest.chain_rng(0, chain.chain_id)
    )
    unexpected = set(result.spans) - set(expected)
    assert not unexpected, f"fragments outside the site set: {sorted(unexpected)[:3]}"
    observed = np.array([result.spans.get(s, 0.0) for s in frequent])
    y = np.array([expected[s] for s in frequent])
    rel = np.abs(observed - y) / y
    z = (observed - y) / np.sqrt(y * (1 - y) / replicates)
    absolute = max(abs(result.spans.get(s, 0.0) - v) for s, v in expected.items())
    print(
        f"{replicates:10d} {rel.max():23.4f} {np.median(rel):15.4f} {absolute:18.5f} "
        f"{np.abs(z).max():19.2f} {result.mean_cuts:14.3f} {p * len(sites):9.3f}"
    )

print("\nsoy + alcalase, DH 10%, h_tot 7.8, exact method, equal mass shares")
chains = substrate.build("soy")
spec = digest.DigestSpec("soy", ENZYME, DH, H_TOT)
result = ruledigest.RuleDigester().run(spec, chains, enzymes.load()[ENZYME])
totals = ruledigest.summary(result, H_TOT)
d = result.diagnostics
spans = sum(
    len(
        ruledigest.expected_chain(
            c.length,
            cleavage.sites(c.sequence, cleavage.endopeptidases(enzymes.load()[ENZYME])),
            0.5,
        ).spans
    )
    for c in chains
    if not c.native_peptide
)
print(f"  {spans} positional fragments, {len(result.peptidome)} distinct peptides")
print(
    f"  peptide mass {totals['peptide_g_per_g_protein']:.12f} g/g, "
    f"1 + water {1 + totals['water_g_per_g_protein']:.12f}"
)
cut = d[d["status"] != "native"]
print(
    f"  max |bond fraction reached - target| on p <= 1 chains: "
    f"{(cut['bond_fraction_reached'] - cut['bond_fraction_target']).abs().max():.2e}"
)
masses = chem.peptide_masses(result.peptidome["peptide"])
grams = result.peptidome["umol_per_g_protein"].to_numpy() * masses * 1e-6
for floor in (1e-9, 1e-6, 1e-3):
    low = result.peptidome["umol_per_g_protein"].to_numpy() < floor
    print(f"  peptides below {floor:g} umol/g: {low.sum():6d} rows, {grams[low].sum():.2e} g/g")
