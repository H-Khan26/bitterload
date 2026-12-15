"""Exact closed forms of the Phase 3 engine against direct Monte Carlo, one case per mechanism.

For each case the engine solves the exposures, then the exact positional peptidome
(Engine.solve) is compared with molecules sampled by Engine.molecules, which simulates the
process directly: each endo stage attacks a molecule with probability 1 - phi and cuts each
still whole bond with that stage's p; each exo stage trims every piece by a Gillespie
simulation with the fragment's own limits (ladder.sample), independent of the closed-form
mapping in ladder.py. A positional span occurs at most once per molecule, so its count over R
molecules is binomial and z = (mean - y) / sqrt(y (1 - y) / R) should look standard normal for
spans expected at least FLOOR times per molecule. Spans the exact form gives zero yield must
never be sampled. Cuts per molecule are compared with their standard error.

Cases beyond the presets: aminopeptidase and dipeptidyl rates both nonzero at one position
(no-split mode; split mode must refuse it), residue-dependent aminopeptidase factors, three
endo stages with phi in the middle one, and component shares on a substrate where one component
has no site on one chain (a 50-residue window of glycinin P04405 without D or E, so the
glutamyl endopeptidase of Alcalase cannot cut it). The largest |z| of each case is listed last.

    uv run python analysis/phase3/xcheck_exact_mc.py
"""

import time
from collections import Counter
from dataclasses import replace

import numpy as np

from bitterload import digest, enzymes, nulls, parameters, substrate
from bitterload.engine import Engine
from bitterload.parameters import Stage
from bitterload.ruledigest import chain_rng
from bitterload.specificity import LadderModel
from bitterload.substrate import Chain

FLOOR = 0.01
H_TOT = 7.8
SEED = 2026

preparations = enzymes.load()
chains = {c.chain_id: c for name in ("soy", "pea") for c in substrate.build(name)}
p3 = parameters.preset("phase3")

two_stage = replace(
    p3,
    plans={
        **p3.plans,
        "alcalase": (
            replace(p3.plans["alcalase"][0], dh_share=0.5),
            Stage(kind="endo", preparation="trypsin", dh_share=0.5, intact_fraction=0.25),
        ),
    },
)
flavour_split = replace(
    p3,
    plans={
        **p3.plans,
        "flavourzyme": (
            Stage(kind="endo", dh_share=0.5, intact_fraction=0.2),
            Stage(kind="exo", dh_share=0.5, split_dipeptides=True),
        ),
    },
)
flavour_heavy = replace(
    p3,
    allocation="per-chain",
    plans={
        **p3.plans,
        "flavourzyme": (Stage(kind="endo", dh_share=0.05), Stage(kind="exo", dh_share=0.95)),
    },
)
SOY3 = ["P04776:20-306", "P02858:121-378", "P19594:82-158"]

# Aminopeptidase unblocked, so at every X-P-Y it races the dipeptidyl peptidase.
overlap = replace(
    p3,
    allocation="per-chain",
    models={
        **p3.models,
        "flavourzyme/leucine aminopeptidase": LadderModel(blocked_p1="", blocked_p1_prime=""),
        "flavourzyme/dipeptidyl peptidase IV": LadderModel(rate=0.7),
    },
)
overlap_split = replace(
    overlap,
    plans={
        **p3.plans,
        "flavourzyme": (
            Stage(kind="endo", dh_share=0.6),
            Stage(kind="exo", dh_share=0.4, split_dipeptides=True),
        ),
    },
)
residue_rates = replace(
    flavour_split,
    models={
        **p3.models,
        "flavourzyme/leucine aminopeptidase": LadderModel(
            residue_factors={
                "L": 4.0,
                "F": 2.0,
                "M": 2.0,
                "A": 0.5,
                "S": 0.3,
                "G": 0.2,
                "E": 0.1,
                "D": 0.1,
            },
            blocked_p1="P",
            blocked_p1_prime="P",
        ),
    },
)
three_stage = replace(
    p3,
    plans={
        **p3.plans,
        "alcalase": (
            replace(p3.plans["alcalase"][0], dh_share=0.4),
            Stage(kind="endo", preparation="trypsin", dh_share=0.3, intact_fraction=0.3),
            Stage(kind="endo", preparation="chymotrypsin", dh_share=0.3),
        ),
    },
)
host = chains["P04405:301-480"]
window = Chain(
    chain_id="window:P04405:339-388",
    accession="WINDOW",
    name="glycinin window without D or E",
    protein_class="test",
    start=339,
    end=388,
    sequence=host.sequence[38:88],
    native_peptide=False,
)
assert not set("DE") & set(window.sequence)
chains[window.chain_id] = window

CASES = [
    # label, params, preparation, chains, DH, mechanism, replicates
    (
        "weighted sites, per-chain (trypsin: matrix + Deng)",
        replace(p3, allocation="per-chain"),
        "trypsin",
        ["P04776:20-306"],
        6.0,
        "one-by-one",
        20000,
    ),
    ("shared exposure (chymotrypsin matrix)", p3, "chymotrypsin", SOY3, 8.0, "one-by-one", 20000),
    (
        "zipper phi = 0.3 (pepsin matrix, per-chain)",
        replace(p3, allocation="per-chain", intact_fraction=0.3),
        "pepsin",
        ["P04776:20-306"],
        6.0,
        "zipper",
        20000,
    ),
    (
        "component shares (alcalase 0.9 / 0.1, shared)",
        p3,
        "alcalase",
        SOY3,
        10.0,
        "one-by-one",
        20000,
    ),
    (
        "two endo stages: alcalase then trypsin with phi 0.25 (shared)",
        two_stage,
        "alcalase",
        SOY3,
        12.0,
        "zipper",
        20000,
    ),
    (
        "endo then exo, dipeptides whole (flavourzyme, shared)",
        p3,
        "flavourzyme",
        ["P02858:121-378", "P08688:1-231"],
        15.0,
        "one-by-one",
        4000,
    ),
    (
        "endo phi 0.2 then exo splitting dipeptides (flavourzyme)",
        flavour_split,
        "flavourzyme",
        ["P02858:121-378", "P08688:1-231"],
        20.0,
        "zipper",
        4000,
    ),
    (
        "exo past its capacity: ladders run out (flavourzyme, per-chain)",
        flavour_heavy,
        "flavourzyme",
        ["P02858:121-378"],
        90.0,
        "one-by-one",
        4000,
    ),
    (
        "aminopeptidase and dipeptidyl rates overlap, no split (flavourzyme, per-chain)",
        overlap,
        "flavourzyme",
        ["P02858:121-378", "P08688:1-231"],
        15.0,
        "one-by-one",
        4000,
    ),
    (
        "residue-dependent aminopeptidase factors, split, phi 0.2 (flavourzyme, shared)",
        residue_rates,
        "flavourzyme",
        ["P02858:121-378", "P08688:1-231"],
        20.0,
        "zipper",
        4000,
    ),
    (
        "three endo stages, phi 0.3 in the middle (alcalase, trypsin, chymotrypsin; shared)",
        three_stage,
        "alcalase",
        SOY3,
        14.0,
        "zipper",
        20000,
    ),
    (
        "shares with a chain one component cannot cut (alcalase on glycinin + D/E-free window)",
        p3,
        "alcalase",
        ["P04776:20-306", window.chain_id],
        10.0,
        "one-by-one",
        20000,
    ),
    (
        "random-cleavage null (every bond, per-chain)",
        nulls.random_params(replace(p3, allocation="per-chain"), preparations["neutrase"]),
        "neutrase",
        ["P04776:20-306"],
        10.0,
        "one-by-one",
        20000,
    ),
]

failures = 0
largest: dict[str, float] = {}
for label, params, key, ids, dh, mechanism, replicates in CASES:
    start = time.time()
    picked = [chains[i] for i in ids]
    spec = digest.DigestSpec("check", key, dh, H_TOT, mechanism=mechanism)
    engine = Engine(params)
    solved = engine.solve(spec, picked, preparations[key])
    print(f"\n{label}: {key}, DH {dh}%, {len(picked)} chain(s), R = {replicates}")
    for w in solved.work:
        exact = solved.populations[w.chain.chain_id]
        counts: Counter[tuple[int, int]] = Counter()
        cuts = []
        rng = chain_rng(SEED, w.chain.chain_id)
        for pieces, n in engine.molecules(w, solved.exo_plans, replicates, rng):
            counts.update(pieces)
            cuts.append(n)
        impossible = [s for s in counts if exact.get(s, 0.0) <= 0.0]
        frequent = [s for s, y in exact.items() if y >= FLOOR]
        y = np.array([exact[s] for s in frequent])
        mean = np.array([counts.get(s, 0) / replicates for s in frequent])
        z = (mean - y) / np.sqrt(y * np.clip(1 - y, 1e-12, None) / replicates)
        expected_cuts = w.endo_cuts + w.exo_cuts
        cuts_arr = np.asarray(cuts, dtype=float)
        z_cuts = (cuts_arr.mean() - expected_cuts) / (cuts_arr.std(ddof=1) / np.sqrt(replicates))
        mass_exact = sum(v * (e - s) for (s, e), v in exact.items()) / w.chain.length
        largest[label] = max(largest.get(label, 0.0), float(np.abs(z).max(initial=0)))
        bad = bool(impossible) or np.abs(z).max(initial=0) > 5.5 or abs(z_cuts) > 4.5
        failures += bad
        print(
            f"  {w.chain.chain_id:16s} spans >= {FLOOR}: {len(frequent):4d}  max|z| "
            f"{np.abs(z).max(initial=0):5.2f}  share |z|>3 {np.mean(np.abs(z) > 3):.4f}  "
            f"impossible sampled {len(impossible)}  cuts exact {expected_cuts:8.4f} "
            f"MC {cuts_arr.mean():8.4f} (z {z_cuts:+.2f})  residues in exact spans "
            f"{mass_exact:.12f}  {'FAIL' if bad else 'OK'}"
        )
    stage_rows = [r for w in solved.work for r in w.rows]
    for kind in ("endo", "exo"):
        rows = [r for r in stage_rows if r["kind"] == kind]
        if rows:
            print(
                f"  {kind} stages: exposure {sorted({round(r['exposure'], 6) for r in rows})}, "
                f"p_raw {min(r['p_raw'] for r in rows):.4f}-{max(r['p_raw'] for r in rows):.4f}, "
                f"status {sorted({r['status'] for r in rows})}"
            )
    print(f"  ({time.time() - start:.1f} s)")

# Split mode cannot use the closed form where both rates race; the engine must refuse it.
spec = digest.DigestSpec("check", "flavourzyme", 15.0, H_TOT)
try:
    Engine(overlap_split).solve(spec, [chains["P02858:121-378"]], preparations["flavourzyme"])
    refused = False
    failures += 1
except ValueError:
    refused = True
print(f"\nsplit dipeptides with overlapping exo rates refused: {refused}")

# On a substrate where the glutamyl endopeptidase has no site at all, it is dropped visibly.
spec = digest.DigestSpec("check", "alcalase", 10.0, H_TOT)
alone = Engine(p3).run(spec, [window], preparations["alcalase"])
dropped = sorted(set(alone.stages["dropped_components"].dropna()))
mixed = Engine(p3).run(spec, [chains["P04776:20-306"], window], preparations["alcalase"])
print(
    f"dropped_components on the window alone: {dropped}; on glycinin + window: "
    f"{sorted(set(mixed.stages['dropped_components'].dropna())) or 'none'}"
)
failures += dropped != ["glutamyl endopeptidase BL"]

print("\nlargest |z| per case:")
for label, value in largest.items():
    print(f"  {value:5.2f}  {label}")
print(f"\n{failures} failing chain(s) or check(s)")
