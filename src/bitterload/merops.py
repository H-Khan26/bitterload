"""Position-specific cleavage matrices from the MEROPS substrate collection (Substrate_search.txt).

For one MEROPS id: cleavages of type synthetic (peptide substrates) and theoretical (predicted,
not observed) are dropped, and a cleavage reported more than once (same substrate and residue
number) counts once. Each remaining cleavage gets weight min(1, cap / n_s), with n_s the cleavages
of its substrate (UniProt accession, else substrate name), so that no substrate contributes more
than `cap` cleavages' worth: one protein cut hundreds of times cannot dominate the matrix.

At each position P4..P4' the weighted residue frequency gets `pseudocount` pseudo-observations
spread by the background, and the factor is frequency over background:

    factor(a) = (n(a) + pseudocount * bg(a)) / (N + pseudocount) / bg(a)

Residues outside the 20 canonical ones and positions past a substrate end are not counted at
that position. The background is the amino-acid composition of UniProtKB/Swiss-Prot release
2026_04 (https://web.expasy.org/docs/relnotes/relstat.html), a proxy for the proteins MEROPS
cleavages come from. A factor above 1 means the residue is enriched at that position.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from bitterload import paths, registry
from bitterload.specificity import POSITIONS, RESIDUES

DATASET = ("merops", "Substrate_search.txt")
OUTPUT = paths.CONFIGS / "merops_matrices.toml"
EXCLUDED_TYPES = ("synthetic", "theoretical")
CAP = 10.0  # assumed: most cleavages one substrate may contribute
PSEUDOCOUNT = 20.0  # assumed: pseudo-observations per position, spread by the background

# Matrices the engine uses: MEROPS id and what it stands for.
TARGETS = {
    "S01.151": "trypsin 1 (class a trypsin)",
    "S01.001": "chymotrypsin A (class a chymotrypsin)",
    "A01.001": "pepsin A (class a pepsin)",
    "M04.001": "thermolysin (proxy for the bacillolysin-type neutral proteases)",
}

# UniProtKB/Swiss-Prot release 2026_04 (04-Nov-2026) amino-acid composition, percent.
SWISSPROT_PERCENT = {
    "A": 8.25, "Q": 3.93, "L": 9.64, "S": 6.66, "R": 5.52, "E": 6.71, "K": 5.79,
    "T": 5.36, "N": 4.06, "G": 7.07, "M": 2.41, "W": 1.10, "D": 5.46, "H": 2.27,
    "F": 3.86, "Y": 2.92, "C": 1.38, "I": 5.90, "P": 4.75, "V": 6.85,
}  # fmt: skip
BACKGROUND_SOURCE = "UniProtKB/Swiss-Prot release 2026_04 amino-acid composition (relstat)"

THREE_LETTER = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E",
    "Gly": "G", "His": "H", "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F",
    "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
}  # fmt: skip

# Columns of Substrate_search.txt (tab-separated, single-quoted, NULL for missing).
COLUMNS = {
    0: "cleavage_id",
    1: "merops_id",
    2: "substrate_name",
    **{4 + i: name for i, name in enumerate(POSITIONS)},
    12: "reference",
    13: "uniprot",
    14: "residue",
    16: "protease",
    20: "evidence",  # MS: mass-spectrometric identification; NT: N-terminal sequencing
    22: "cleavage_type",
}


@dataclass(frozen=True)
class Matrix:
    merops_id: str
    factors: dict[str, dict[str, float]]  # position -> residue -> factor
    counts: dict[str, dict[str, float]]  # weighted residue counts per position
    cleavages: int  # after dropping excluded types and duplicates
    cleavages_dropped_type: int
    cleavages_duplicate: int
    substrates: int
    cleavages_effective: float  # Kish: (sum w)^2 / sum w^2
    substrates_effective: float  # Kish over each substrate's total weight
    top_substrate_share_raw: float  # largest substrate's share of cleavages before weighting
    top_substrate_share: float  # and of the total weight after


def background() -> dict[str, float]:
    total = sum(SWISSPROT_PERCENT.values())
    return {residue: SWISSPROT_PERCENT[residue] / total for residue in RESIDUES}


def read(path: Path | None = None) -> pd.DataFrame:
    """Every cleavage of the collection with one-letter P4..P4' ('' when absent or unusual)."""
    path = path or registry.require(*DATASET)
    raw = pd.read_csv(
        path,
        sep="\t",
        header=None,
        quotechar="'",
        keep_default_na=False,
        dtype=str,
        encoding="latin-1",
        usecols=list(COLUMNS),
    ).rename(columns=COLUMNS)
    for position in POSITIONS:
        raw[position] = raw[position].map(THREE_LETTER).fillna("")
    for column in ("uniprot", "residue", "evidence"):
        raw[column] = raw[column].replace("NULL", "")
    raw["reference"] = raw["reference"].str.extract(r"<%(.*?)\[", expand=False).fillna("")
    return raw


def matrix(
    cleavages: pd.DataFrame,
    merops_id: str,
    *,
    cap: float = CAP,
    pseudocount: float = PSEUDOCOUNT,
    bg: dict[str, float] | None = None,
) -> Matrix:
    bg = bg or background()
    rows = cleavages[cleavages["merops_id"] == merops_id]
    kept = rows[~rows["cleavage_type"].isin(EXCLUDED_TYPES)].copy()
    dropped_type = len(rows) - len(kept)
    kept["substrate"] = kept["uniprot"].where(kept["uniprot"] != "", kept["substrate_name"])
    # Same substrate and residue number is the same cleavage; without a number, the same octamer.
    kept["site"] = kept["residue"].where(kept["residue"] != "", kept[list(POSITIONS)].sum(axis=1))
    unique = kept.drop_duplicates(["substrate", "site", "P1"])
    if unique.empty:
        raise ValueError(f"no usable cleavages for {merops_id}")
    per_substrate = unique.groupby("substrate")["site"].transform("size").to_numpy(dtype=float)
    weight = np.minimum(1.0, cap / per_substrate)
    totals = pd.Series(weight).groupby(unique["substrate"].to_numpy()).sum()
    raw_counts = unique["substrate"].value_counts()

    factors: dict[str, dict[str, float]] = {}
    counts: dict[str, dict[str, float]] = {}
    for position in POSITIONS:
        residues = unique[position].to_numpy()
        n = {r: float(weight[residues == r].sum()) for r in RESIDUES}
        total = sum(n.values())
        counts[position] = n
        factors[position] = {
            r: (n[r] + pseudocount * bg[r]) / (total + pseudocount) / bg[r] for r in RESIDUES
        }
    return Matrix(
        merops_id=merops_id,
        factors=factors,
        counts=counts,
        cleavages=len(unique),
        cleavages_dropped_type=dropped_type,
        cleavages_duplicate=len(kept) - len(unique),
        substrates=int(unique["substrate"].nunique()),
        cleavages_effective=float(weight.sum() ** 2 / (weight**2).sum()),
        substrates_effective=float(totals.sum() ** 2 / (totals**2).sum()),
        top_substrate_share_raw=float(raw_counts.iloc[0] / len(unique)),
        top_substrate_share=float(totals.max() / totals.sum()),
    )


def matrices(path: Path | None = None) -> dict[str, Matrix]:
    cleavages = read(path)
    return {merops_id: matrix(cleavages, merops_id) for merops_id in TARGETS}


def toml_text(built: dict[str, Matrix], source_sha256: str) -> str:
    """The matrices as configs/merops_matrices.toml, with provenance in the header."""
    lines = [
        "# Position-specific cleavage matrices derived from MEROPS (bitterload.merops;",
        "# regenerate with `bitterload engine matrices`). Every factor here is status 'derived':",
        "# computed from the cited MEROPS collection, not fitted. Factor = weighted frequency at",
        "# the position over background; residues absent from a position have factor 1.",
        f"# Source: {registry.load_manifest()['merops'].source}",
        f"# Substrate_search.txt sha256 {source_sha256}",
        f"# Excluded cleavage types: {', '.join(EXCLUDED_TYPES)}; duplicates (substrate, residue)",
        f"# counted once; per-substrate cap {CAP:g}; pseudocount {PSEUDOCOUNT:g}.",
        f"# Background: {BACKGROUND_SOURCE}.",
        "",
    ]
    for merops_id, built_matrix in built.items():
        lines += [
            f'["{merops_id}"]',
            f'description = "{TARGETS[merops_id]}"',
            'status = "derived"',
            f"cleavages = {built_matrix.cleavages}",
            f"cleavages_effective = {built_matrix.cleavages_effective:.1f}",
            f"substrates = {built_matrix.substrates}",
            f"substrates_effective = {built_matrix.substrates_effective:.1f}",
            f"top_substrate_share_raw = {built_matrix.top_substrate_share_raw:.4f}",
            f"top_substrate_share = {built_matrix.top_substrate_share:.4f}",
            "",
            f'["{merops_id}".factors]',
        ]
        for position in POSITIONS:
            cells = ", ".join(f"{r} = {built_matrix.factors[position][r]:.4g}" for r in RESIDUES)
            lines.append(f'"{position}" = {{ {cells} }}')
        lines.append("")
    return "\n".join(lines)


def write(path: Path | None = None) -> Path:
    source = registry.require(*DATASET)
    built = matrices(source)
    target = path or OUTPUT
    target.write_text(toml_text(built, registry.sha256_of(source)))
    return target
