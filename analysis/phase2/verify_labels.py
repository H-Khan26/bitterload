"""Check the Phase 2 label table against the raw files and the planning-stage counts.

Run from the repository root with `uv run python analysis/phase2/verify_labels.py`. It reads the
pinned BPS dump and the curated tables a second time, by hand, and compares what it finds with
what labels.py built, then recomputes the split invariants and the 80% identity figure under
three definitions of identity.
"""

from __future__ import annotations

import json
import re

import pandas as pd

from bitterload import chem, labels, paths, registry, splits

PLANNING = {
    "peptides with a numeric threshold": 369,
    "  of five residues or fewer": 242,
    "  of six to ten residues": 99,
    "  of eleven residues or more": 28,
    "BPS peptides with a numeric threshold": 336,
    "peptides tested and found not bitter": 303,
    "tier A peptides": 164,
    "peptides in more than one source": 220,
    "  differing by more than 0.5 log": 16,
    "  differing by more than 1 log": 6,
    "original references": 54,
    "plant peptides": 57,
}


def raw_bps() -> pd.DataFrame:
    frame = pd.read_csv(registry.require(*labels.BPS), encoding="utf-8-sig", dtype=str).fillna("")
    frame.columns = [c.replace("ï»¿", "") for c in frame.columns]
    return frame


def bps_by_hand() -> dict[str, int]:
    """Counts straight off the deposited file, without going through labels.py."""
    rows = raw_bps()
    # BPS's own alpha-linkage prefix and hydrochloride suffix are stripped, as the reader does.
    sequences = rows["amino acid sequence"].str.strip().map(labels.canonical_form)
    canonical = sequences.map(lambda s: chem.is_canonical(s) and len(s) >= 2)
    bitter = rows["taste quality (1)"].str.strip() == "bitter"
    not_bitter = rows["taste quality (1)"].str.strip() == "not bitter"
    threshold = rows["BTT [mmol/L]"].str.strip() != ""
    tasted = rows["Taste threshold [mmol/L]"].str.strip()
    censoring = tasted.str.contains(">")
    excluded_with_threshold = rows[~canonical & threshold]["amino acid sequence"]
    return {
        "rows": len(rows),
        "canonical peptide rows": int(canonical.sum()),
        "peptides with a numeric threshold": sequences[canonical & threshold].nunique(),
        "bitter rows without a threshold": int((canonical & bitter & ~threshold).sum()),
        "not bitter peptides": sequences[canonical & not_bitter].nunique(),
        "not bitter rows stating a concentration": int((canonical & not_bitter & censoring).sum()),
        "not bitter rows with another taste's threshold": int(
            (canonical & not_bitter & ~censoring & (tasted != "")).sum()
        ),
        "excluded entries that carry a threshold": len(excluded_with_threshold),
        "alpha-glutamyl rows kept, with a threshold": int(
            (rows["amino acid sequence"].str.contains("Î±-") & canonical & threshold).sum()
        ),
        "rows whose own figure is dropped as a bad value": sum(
            (sequence, printed) in labels.BAD_VALUES
            for sequence, printed in zip(sequences, rows["BTT [mmol/L]"].str.strip(), strict=True)
        ),
        "single amino acids with a threshold": int(
            (sequences.str.len() == 1).mul(threshold).sum()  # type: ignore[arg-type]
        ),
    }


def identity_variants(peptides: list[str]) -> dict[str, float]:
    """Singleton share at 80% identity under three ways of measuring identity."""
    out = {}
    for name, subset in (
        ("all peptides", peptides),
        ("five residues or more", [p for p in peptides if len(p) >= 5]),
    ):
        clusters = splits.identity_clusters(subset)
        sizes = pd.Series(clusters).value_counts()
        out[f"{name}: matches over the longer sequence"] = round(float((sizes == 1).mean()), 4)
    # Identity over the shorter sequence, the CD-HIT convention, clusters more aggressively.
    order = sorted(peptides, key=lambda p: (-len(p), p))
    representatives: list[str] = []
    assigned = {}
    for peptide in order:
        for representative in representatives:
            left, right = peptide, representative
            rows, columns = len(left), len(right)
            previous = [0] * (columns + 1)
            for i in range(1, rows + 1):
                current = [0] * (columns + 1)
                for j in range(1, columns + 1):
                    current[j] = (
                        previous[j - 1] + 1
                        if left[i - 1] == right[j - 1]
                        else max(previous[j], current[j - 1])
                    )
                previous = current
            if previous[columns] / min(rows, columns) >= splits.IDENTITY:
                assigned[peptide] = representative
                break
        else:
            representatives.append(peptide)
            assigned[peptide] = peptide
    sizes = pd.Series(assigned).value_counts()
    out["all peptides: matches over the shorter sequence"] = round(float((sizes == 1).mean()), 4)
    # Ungapped, equal length only: the strictest reading of "80% identical".
    groups: dict[str, str] = {}
    representatives = []
    for peptide in order:
        for representative in representatives:
            if len(peptide) != len(representative):
                continue
            matches = sum(a == b for a, b in zip(peptide, representative, strict=True))
            if matches / len(peptide) >= splits.IDENTITY:
                groups[peptide] = representative
                break
        else:
            representatives.append(peptide)
            groups[peptide] = peptide
    sizes = pd.Series(groups).value_counts()
    out["all peptides: ungapped, equal length only"] = round(float((sizes == 1).mean()), 4)
    return out


def main() -> None:
    built = labels.build()
    records = built.records
    pooled = labels.pool(records)
    folds = splits.assign(pooled)
    numeric = pooled[pooled["status"] == "threshold"]

    print("== BPS-1000 read a second time, by hand")
    for key, value in bps_by_hand().items():
        print(f"  {key:52s} {value}")

    print("\n== built table against the planning-stage counts")
    found = {
        "peptides with a numeric threshold": len(numeric),
        "  of five residues or fewer": int((numeric["length"] <= 5).sum()),
        "  of six to ten residues": int(numeric["length"].between(6, 10).sum()),
        "  of eleven residues or more": int((numeric["length"] >= 11).sum()),
        "BPS peptides with a numeric threshold": records[
            (records["source"] == "bps-dump") & records["log10_threshold_m"].notna()
        ]["peptide"].nunique(),
        "peptides tested and found not bitter": int(
            pooled["status"].isin(["censored", "untested_concentration"]).sum()
        ),
        "tier A peptides": int((pooled["licence_tier"] == "A").sum()),
        "peptides in more than one source": int((pooled["n_sources"] > 1).sum()),
        "original references": numeric["primary_reference"].nunique(),
        "plant peptides": int(numeric["plant_source"].sum()),
    }
    cross = labels.cross_source_disagreement(pooled, records)
    found["  differing by more than 0.5 log"] = int((cross["spread_log10"] > 0.5).sum())
    found["  differing by more than 1 log"] = int((cross["spread_log10"] > 1.0).sum())
    for key, plan in PLANNING.items():
        got = found.get(key)
        mark = "same" if got == plan else f"differs by {got - plan:+d}" if got is not None else "-"
        print(f"  {key:52s} planned {plan:4d}  built {got if got is not None else '-':>4}  {mark}")

    print("\n== peptides with a number from more than one source")
    print(f"  {len(cross)} peptides; the widest ten:")
    for row in cross.head(10).itertuples():
        print(f"    {row.peptide:12s} {row.spread_log10:5.2f} log  {row.values}")

    print("\n== censoring")
    censored = pooled[pooled["status"] == "censored"]
    print(f"  peptides right-censored with a stated concentration: {len(censored)}")
    open_ended = int((pooled["status"] == "untested_concentration").sum())
    other_taste = int(records["other_taste_threshold_mmol_l"].notna().sum())
    print(f"  not bitter with nothing on record: {open_ended}")
    print(f"  records carrying another taste's threshold: {other_taste}")

    print("\n== identity at 80%")
    for key, value in identity_variants(sorted(pooled["peptide"])).items():
        print(f"  {key:52s} {value:.1%} singletons")

    print("\n== split invariants")
    for design in labels.DESIGNS:
        assignment = folds[["peptide", design]].drop_duplicates()
        print(
            f"  {design:17s} peptides {len(assignment)}, "
            f"one fold each: {len(assignment) == len(folds)}"
        )
    owners: dict[str, str] = {}
    spanning = 0
    for row in folds.itertuples():
        peptide = row.peptide
        for start in range(len(peptide) - splits.KMER + 1):
            stretch = peptide[start : start + splits.KMER]
            spanning += owners.setdefault(stretch, row.kmer) != row.kmer
    print(f"  4-mers spanning two components: {spanning}")
    short = folds[folds["peptide"].str.len() < splits.KMER]
    by_composition = short.groupby(short["peptide"].map(lambda p: "".join(sorted(p))))[
        "kmer"
    ].nunique()
    print(f"  compositions split over two components: {int((by_composition > 1).sum())}")

    print("\n== fold sizes by stratum, labelled peptides")
    for design in labels.DESIGNS:
        sizes = splits.fold_sizes(folds, design)
        gate = splits.summary(folds, design, holdout=splits.HOLDOUT_FOLD.get(design))["gate2"]
        print(
            f"  {design:21s} {len(sizes):3d} folds, largest {int(sizes['total'].max()):3d}, "
            f"pooled {gate['pooled_out_of_fold_by_stratum']}, "
            f"folds per stratum {gate['folds_contributing_per_stratum']}"
        )
    print("  leave-laboratory-out, folds of five peptides or more:")
    labs = splits.fold_sizes(folds, "leave_laboratory_out")
    print(labs[labs["total"] >= 5].to_string().replace("\n", "\n    "))

    print("\n== leakage: a 4-mer or composition shared with a peptide in another fold")
    print("  " + splits.leakage_shares(folds).to_string().replace("\n", "\n  "))

    print("\n== free amino acids, which stay out of the peptide tables")
    amino_acids = labels.free_amino_acids()
    with_threshold = amino_acids[amino_acids["log10_threshold_m"].notna()]
    print(
        "  "
        + with_threshold[["residue", "log10_threshold_m", "raw_value_mmol_l", "reference"]]
        .to_string(index=False)
        .replace("\n", "\n  ")
    )
    print(f"  no threshold on record: {labels.residues_without_a_threshold(amino_acids)}")
    assert not set(amino_acids["residue"]) & set(pooled["peptide"]), "a residue reached the pool"

    print("\n== built tables against the latest committed run record")
    runs = sorted((paths.RESULTS / "phase2" / "labels").glob("*/run.json"))
    record = json.loads(runs[-1].read_text()) if runs else {}
    committed = json.loads((runs[-1].parent / "summary.json").read_text())["tables"] if runs else {}
    built_now = labels.table_digests()
    drift = {
        name: (digest, built_now.get(name))
        for name, digest in committed.items()
        if built_now.get(name) != digest
    }
    print(
        f"  run {runs[-1].parent.name if runs else '-'} at commit {record.get('git_sha', '-')[:7]}"
    )
    for name, (was, now) in drift.items():
        print(f"  DRIFT {name}: committed {was[:16]}, built {now[:16] if now else 'missing'}")
    assert not drift, f"built tables differ from the committed run record: {sorted(drift)}"
    print(f"  {len(committed)} tables match the committed digests")

    print("\n== files on disk")
    for name, digest in labels.table_digests().items():
        print(f"  {name:40s} {digest}")
    cheese = registry.sha256_of(paths.CURATED / "kuhfeld2023" / "thresholds.csv")
    reasons = built.exclusions["reason"].nunique()
    print(f"  curated cheese table: {cheese}")
    print(f"  exclusions: {len(built.exclusions)} entries, {reasons} reasons")
    assert not re.search(r"\s", "".join(pooled["peptide"])), "a pooled peptide carries whitespace"


if __name__ == "__main__":
    main()
