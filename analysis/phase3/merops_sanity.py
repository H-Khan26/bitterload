"""Sanity of the MEROPS matrices against known specificity, and of their redundancy guard.

For each matrix: cleavages and substrates behind it (raw and effective), the residues ranked
by factor at the positions that define the enzyme, and assertions of textbook specificity:
  trypsin       P1 K and R far above every other residue; P1' P depleted
  chymotrypsin  P1 Y, F, W, L the top aromatic/leucine set; P1' P depleted
  pepsin        P1 and P1' led by hydrophobic or aromatic residues (F, L, W, Y, M)
  thermolysin   P1' I, L, V, F the top four; P2' P depleted
The committed configs/merops_matrices.toml must equal what the code derives from the file.
Then the per-substrate cap: matrices without it (cap = inf) and the largest substrate's share
of the weight, to show how much one substrate would otherwise steer a matrix.

    uv run python analysis/phase3/merops_sanity.py
"""

import tomllib

import numpy as np

from bitterload import merops, parameters, registry

cleavages = merops.read()
committed = tomllib.loads(parameters.MATRICES.read_text())
source = registry.require(*merops.DATASET)
fresh = merops.toml_text(merops.matrices(source), registry.sha256_of(source))
print(f"committed matrices equal a fresh derivation: {fresh == parameters.MATRICES.read_text()}")


def ranked(m: merops.Matrix, position: str, n: int = 6) -> list[tuple[str, float]]:
    column = m.factors[position]
    return sorted(column.items(), key=lambda kv: -kv[1])[:n]


CHECKS = {
    "S01.151": [
        ("P1", lambda f: min(f["K"], f["R"]) > 50 * max(v for r, v in f.items() if r not in "KR")),
        ("P1'", lambda f: f["P"] < 0.1),
    ],
    "S01.001": [
        (
            "P1",
            lambda f: {r for r, _ in sorted(f.items(), key=lambda kv: -kv[1])[:4]} == set("YFWL"),
        ),
        ("P1'", lambda f: f["P"] < 0.3),
    ],
    "A01.001": [
        ("P1", lambda f: sorted(f, key=lambda r: -f[r])[0] in "FLWYM"),
        ("P1'", lambda f: sorted(f, key=lambda r: -f[r])[0] in "FLWYM"),
    ],
    "M04.001": [
        (
            "P1'",
            lambda f: {r for r, _ in sorted(f.items(), key=lambda kv: -kv[1])[:4]} == set("ILVF"),
        ),
        ("P2'", lambda f: f["P"] < 0.1),
    ],
}

failures = 0
for merops_id, description in merops.TARGETS.items():
    m = merops.matrix(cleavages, merops_id)
    uncapped = merops.matrix(cleavages, merops_id, cap=float("inf"))
    print(f"\n{merops_id} {description}")
    print(
        f"  cleavages {m.cleavages} (dropped: {m.cleavages_dropped_type} synthetic or "
        f"theoretical, {m.cleavages_duplicate} duplicates), effective {m.cleavages_effective:.0f}; "
        f"substrates {m.substrates}, effective {m.substrates_effective:.1f}; largest substrate "
        f"{m.top_substrate_share_raw:.1%} of cleavages, {m.top_substrate_share:.1%} of weight"
    )
    rows = cleavages[
        (cleavages["merops_id"] == merops_id)
        & ~cleavages["cleavage_type"].isin(merops.EXCLUDED_TYPES)
    ]
    top_refs = rows["reference"].replace("", "no reference").value_counts(normalize=True)
    print(
        f"  {rows['reference'].nunique()} references; mass-spectrometric identifications "
        f"{(rows['evidence'] == 'MS').mean():.1%}; largest: "
        + "; ".join(f"{ref} {share:.1%}" for ref, share in top_refs.head(2).items())
    )
    # Proteomics artefact: K and R depleted and D, E, P enriched away from the scissile bond.
    for subset, frame in (
        ("MS", cleavages[cleavages["evidence"] == "MS"]),
        ("non-MS", cleavages[cleavages["evidence"] != "MS"]),
    ):
        try:
            part = merops.matrix(frame, merops_id)
        except ValueError:
            continue
        cells = "  ".join(
            f"{pos} K {part.factors[pos]['K']:.2f} R {part.factors[pos]['R']:.2f} "
            f"DEP {np.mean([part.factors[pos][r] for r in 'DEP']):.2f}"
            for pos in ("P3", "P2", "P2'", "P3'", "P4'")
        )
        print(f"  {subset:6s} ({part.cleavages:5d}) {cells}")
    for position in ("P2", "P1", "P1'", "P2'"):
        top = ", ".join(f"{r} {v:.2f}" for r, v in ranked(m, position))
        top_raw = ", ".join(f"{r} {v:.2f}" for r, v in ranked(uncapped, position, 4))
        print(f"  {position:4s} {top:60s} uncapped: {top_raw}")
    for position, test in CHECKS[merops_id]:
        ok = bool(test(m.factors[position]))
        failures += not ok
        print(f"  check {position}: {'OK' if ok else 'FAIL'}")
    stored = committed[merops_id]["factors"]
    gap = max(
        abs(stored[p][r] - m.factors[p][r]) / m.factors[p][r]
        for p in m.factors
        for r in m.factors[p]
    )
    print(f"  committed vs derived: max relative difference {gap:.1e} (4 significant digits)")
print(f"\n{failures} failed check(s)")
