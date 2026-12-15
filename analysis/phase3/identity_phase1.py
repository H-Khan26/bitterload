"""The engine with the phase1 preset against the Phase 1 rule-level engine, bit for bit.

With 0/1 rule weights, per-chain allocation, phi = 0 and no exo pass, engine.Engine must
produce the same peptidome and diagnostics as ruledigest.RuleDigester, floats included, for
every treatment the skeleton predicts, both at the reported DH and under complete digestion,
and the same Monte Carlo peptidome for a seeded sample. Given a skeleton run directory, the
script also compares its CSVs byte for byte with the committed Phase 1 closing run.

    uv run python analysis/phase3/identity_phase1.py [results/skeleton/<run>]
"""

import filecmp
import sys
from dataclasses import replace

from bitterload import digest, enzymes, parameters, paths, ruledigest, skeleton, substrate
from bitterload.engine import Engine

REFERENCE = paths.RESULTS / "skeleton" / "20261215T183740Z-6ba483d"
FILES = ("predictions.csv", "skipped.csv", "diagnostics.csv", "scored.csv", "baselines.csv")

config = skeleton.load_config()
preparations = enzymes.load()
todo, _ = skeleton.select(config, preparations)
params = parameters.preset("phase1")
chains: dict[str, list] = {}
mismatches = 0
for row in todo.to_dict(orient="records"):
    name = row["substrate_config"]
    chains.setdefault(name, substrate.build(name))
    preparation = preparations[row["preparation"]]
    spec = digest.DigestSpec(name, preparation.key, row["dh_percent"], row["h_tot_reported"])
    for complete in (False, True):
        old = ruledigest.RuleDigester(complete=complete).run(spec, chains[name], preparation)
        new = Engine(params, complete=complete).run(spec, chains[name], preparation)
        same = old.peptidome.equals(new.peptidome) and old.diagnostics.equals(new.diagnostics)
        if not same:
            mismatches += 1
            print(f"MISMATCH {row['treatment_id']} complete={complete}")
print(f"{len(todo)} treatments x (reported DH, complete): {mismatches} mismatch(es)")

spec = digest.DigestSpec("soy", "alcalase", 10.0, 7.8, replicates=300, seed=5)
old = ruledigest.RuleDigester(method="monte-carlo").run(
    spec, chains["soy"], preparations["alcalase"]
)
new = Engine(params, method="monte-carlo").run(spec, chains["soy"], preparations["alcalase"])
same = old.peptidome.equals(new.peptidome) and old.diagnostics.equals(new.diagnostics)
print(f"Monte Carlo soy + alcalase, 300 replicates, seed 5: identical {same}")

if len(sys.argv) > 1:
    run = paths.ROOT / sys.argv[1]
    for file_name in FILES:
        same = filecmp.cmp(REFERENCE / file_name, run / file_name, shallow=False)
        print(f"{run.name}/{file_name} vs {REFERENCE.name}: {'identical' if same else 'DIFFERS'}")

# Shared allocation with rule weights is a different model, not the Phase 1 one.
spec = digest.DigestSpec("soy", "alcalase", 10.0, 7.8)
phase1 = ruledigest.RuleDigester().run(spec, chains["soy"], preparations["alcalase"])
shared = Engine(replace(params, allocation="shared")).run(
    spec, chains["soy"], preparations["alcalase"]
)
differs = not shared.peptidome.equals(phase1.peptidome)
print(f"shared allocation differs from Phase 1 as it should: {differs}")
