"""Mass balance and DH reached for the Phase 3 engine and the nulls on pea and soy.

Peptide mass must equal 1 g plus the water of every cut, endo and exo (ruledigest.summary).
The DH reached must equal the target on the digested chains: native peptides are not digested,
so the mixture falls short by their share, as in Phase 1. With nothing saturated,
sum over chains of umol x bond_fraction_target x bonds is the bonds the digest must cut; a
saturated stage reaches its capacity instead and is reported. Per-chain allocation must hit
every chain's target; shared allocation only the mixture's.

    uv run python analysis/phase3/xcheck_balance.py
"""

from dataclasses import replace

from bitterload import digest, enzymes, nulls, parameters, ruledigest, substrate
from bitterload.engine import Engine
from bitterload.parameters import Stage

H_TOT = 7.8
preparations = enzymes.load()
chains = {name: substrate.build(name) for name in ("pea", "soy")}
p1 = parameters.preset("phase1")
p3 = parameters.preset("phase3")
zipper = replace(p3, intact_fraction=0.3)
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
sequential = replace(
    p3,
    plans={
        **p3.plans,
        "alcalase": (
            replace(p3.plans["alcalase"][0], dh_share=0.6),
            Stage(kind="endo", preparation="trypsin", dh_share=0.2),
            Stage(kind="exo", preparation="flavourzyme", dh_share=0.2),
        ),
    },
)

CASES = [
    ("phase1", lambda: Engine(p1), ["trypsin", "alcalase", "neutrase", "papain", "flavourzyme"]),
    (
        "phase3",
        lambda: Engine(p3),
        ["trypsin", "chymotrypsin", "pepsin", "alcalase", "protamex", "neutrase", "flavourzyme"],
    ),
    ("phase3 per-chain", lambda: Engine(replace(p3, allocation="per-chain")), ["flavourzyme"]),
    ("phase3 phi 0.3", lambda: Engine(zipper), ["trypsin", "alcalase"]),
    ("flavourzyme phi 0.2 + split", lambda: Engine(flavour_split), ["flavourzyme"]),
    ("alcalase, trypsin, flavourzyme exo", lambda: Engine(sequential), ["alcalase"]),
    ("random-cleavage null", lambda: nulls.RandomCleavage(p3), ["trypsin"]),
    ("shuffled-substrate null", lambda: nulls.ShuffledSubstrate(Engine(p3), seed=3), ["trypsin"]),
    ("length-matched null (MC)", lambda: nulls.length_matched(p3), ["trypsin", "flavourzyme"]),
]

worst_mass = worst_dh = 0.0
print(
    f"{'case':36s} {'substrate':9s} {'enzyme':12s} {'DH':>4s} {'reached':>9s} {'needed':>9s} "
    f"{'|mass - (1 + water)|':>20s} {'per-chain gap':>13s} saturated"
)
for label, make, keys in CASES:
    for name, picked in chains.items():
        for key in keys:
            for dh in (5.0, 15.0):
                mechanism = "zipper" if "phi" in label else "one-by-one"
                spec = digest.DigestSpec(name, key, dh, H_TOT, mechanism=mechanism, seed=1)
                result = make().run(spec, picked, preparations[key])
                totals = ruledigest.summary(result, H_TOT)
                d = result.diagnostics
                live = d[d["status"] != "native"]
                needed = live["umol_per_g_protein"] * live["bond_fraction_target"] * live["bonds"]
                needed_dh = float(needed.sum()) / 1000.0 / H_TOT * 100.0
                mass_gap = abs(
                    totals["peptide_g_per_g_protein"] - 1.0 - totals["water_g_per_g_protein"]
                )
                saturated = int((d["status"] == "saturated").sum())
                per_chain = (live["bond_fraction_reached"] - live["bond_fraction_target"]).abs()
                exact = "MC" not in label
                if exact:
                    worst_mass = max(worst_mass, mass_gap)
                    if not saturated:
                        worst_dh = max(
                            worst_dh, abs(totals["dh_reached_percent"] - needed_dh) / needed_dh
                        )
                print(
                    f"{label:36s} {name:9s} {key:12s} {dh:4.0f} "
                    f"{totals['dh_reached_percent']:9.5f} {needed_dh:9.5f} {mass_gap:20.2e} "
                    f"{per_chain.max():13.2e} {saturated}"
                )
print(f"\nexact methods: worst |mass - (1 + water)| {worst_mass:.2e} g/g")
print(f"exact methods, nothing saturated: worst relative |DH reached - needed| {worst_dh:.2e}")
