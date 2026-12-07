"""Zero-miscleavage cross-check of the rule-level engine against pyteomics.

At p = 1 every site is cut, so the engine's fragments must equal an independent regex cleavage
with no missed cleavages. Run with pyteomics layered on the project environment:

    uv run --with pyteomics python analysis/phase1/xcheck_pyteomics.py
"""

from collections import Counter

import numpy as np
from pyteomics import parser

from bitterload import cleavage, digest, enzymes, ruledigest, substrate

# Regexes equivalent to configs/enzymes.toml; a match ends at the cut. Trypsin and chymotrypsin
# are the required pair; the others cover the P1', P2', P2 and union rule kinds.
REGEX = {
    "trypsin": r"[KR](?=[^P])",  # P1 K/R, no cut before P
    "chymotrypsin": r"[YFWL](?=[^P])",
    "neutrase": r".(?=[ILVF](?!P))",  # P1' I/L/V/F, vetoed by P at P2'
    "papain": r"(?<=[VLIFYW]).(?=.)",  # P2 hydrophobic
    "alcalase": r"[FWYMLASKED](?=.)",  # union of subtilisin and glutamyl endopeptidase rules
}

preparations = enzymes.load()
chains = substrate.build("soy")
failures = 0
for key, regex in REGEX.items():
    components = cleavage.endopeptidases(preparations[key])
    for chain in chains:
        sites = cleavage.sites(chain.sequence, components)
        result = ruledigest.digest_chain(chain.length, sites, 1.0, 1, np.random.default_rng(0))
        ours = Counter()
        for (start, end), copies in result.spans.items():
            ours[chain.sequence[start:end]] += copies
        theirs = Counter(p for _, p in parser.xcleave(chain.sequence, regex, 0))
        unique = parser.cleave(chain.sequence, regex, 0, min_length=1)
        same = ours == theirs and set(ours) == unique
        failures += not same
        print(
            f"{key:12s} {chain.chain_id:16s} sites {len(sites):3d} fragments "
            f"{sum(ours.values()):5.0f} engine / {sum(theirs.values()):3d} pyteomics "
            f"unique {len(ours):3d} / {len(unique):3d} {'OK' if same else 'MISMATCH'}"
        )
print(f"{failures} mismatch(es) over {len(REGEX) * len(chains)} enzyme-chain pairs")

# The same through the full engine: a DH far above reach saturates every chain at p = 1, and the
# peptidome divided by the chain's abundance must be the pyteomics fragment counts.
for key in ("trypsin", "chymotrypsin"):
    regex = REGEX[key]
    for chain, method in [(c, m) for c in chains[:2] for m in ruledigest.METHODS]:
        spec = digest.DigestSpec("soy", key, 100.0, 7.8, replicates=5, seed=1)
        result = ruledigest.RuleDigester(method=method).run(spec, [chain], preparations[key])
        umol = result.diagnostics["umol_per_g_protein"].iloc[0]
        peptidome = result.peptidome.set_index("peptide")["umol_per_g_protein"]
        ours = {p: round(u / umol, 9) for p, u in peptidome.items()}
        theirs = Counter(p for _, p in parser.xcleave(chain.sequence, regex, 0))
        same = ours == {p: float(n) for p, n in theirs.items()}
        status = result.diagnostics["status"].iloc[0]
        verdict = "OK" if same else "MISMATCH"
        print(f"engine {method:11s} {key:12s} {chain.chain_id:16s} {status} {verdict}")
