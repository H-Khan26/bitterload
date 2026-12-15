"""Held-out designs over the pooled label table, all deterministic and peptide-disjoint.

Four designs, each assigning every peptide to exactly one fold:
  leave-study-out  folds are original-reference groups
  plant-holdout    one held-out fold of plant-derived peptides against the rest
  kmer             connected components of peptides sharing any 4-residue stretch
  identity-cluster near-duplicate removal at 80% identity; never a fold definition

Gate 2 resamples held-out reference groups and makes no statement for a length stratum with
fewer than MIN_HELD_OUT peptides, so every design reports its fold sizes by stratum.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import pandas as pd

from bitterload import predict

MIN_HELD_OUT = 30  # peptides a held-out stratum needs before Gate 2 reads it
KMER = 4
IDENTITY = 0.8


class Union:
    """Union-find over peptides, so component membership does not depend on input order."""

    def __init__(self, items: Iterable[str]) -> None:
        self.parent = {item: item for item in items}

    def find(self, item: str) -> str:
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, left: str, right: str) -> None:
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def kmer_components(peptides: Sequence[str], *, k: int = KMER) -> dict[str, str]:
    """Peptide -> component id; peptides sharing any k-mer land in one component.

    Peptides shorter than k have no k-mer, so di- and tripeptides are grouped by their unordered
    composition instead: AV and VA share a group, AV and AL do not.
    """
    union = Union(peptides)
    owner: dict[str, str] = {}
    for peptide in sorted(peptides):
        if len(peptide) < k:
            key = "composition:" + "".join(sorted(peptide))
        else:
            for start in range(len(peptide) - k + 1):
                stretch = peptide[start : start + k]
                if stretch in owner:
                    union.union(owner[stretch], peptide)
                else:
                    owner[stretch] = peptide
            continue
        if key in owner:
            union.union(owner[key], peptide)
        else:
            owner[key] = peptide
    return {peptide: union.find(peptide) for peptide in peptides}


def _identity(left: str, right: str) -> float:
    """Residues matched by the longest common subsequence over the longer sequence."""
    rows = len(left)
    columns = len(right)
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
    return previous[columns] / max(rows, columns)


def identity_clusters(peptides: Sequence[str], *, threshold: float = IDENTITY) -> dict[str, str]:
    """Greedy clustering at an identity threshold, longest peptide first as representative."""
    order = sorted(peptides, key=lambda p: (-len(p), p))
    clusters: dict[str, str] = {}
    representatives: list[str] = []
    for peptide in order:
        for representative in representatives:
            if len(peptide) < threshold * len(representative):
                continue
            if _identity(peptide, representative) >= threshold:
                clusters[peptide] = representative
                break
        else:
            representatives.append(peptide)
            clusters[peptide] = peptide
    return clusters


def assign(pooled: pd.DataFrame) -> pd.DataFrame:
    """Every design's fold for every peptide, one row per peptide."""
    frame = pooled[
        ["peptide", "stratum", "status", "plant_source", "primary_reference", "food_source"]
    ].copy()
    frame["leave_study_out"] = frame["primary_reference"]
    frame["plant_holdout"] = ["plant" if plant else "rest" for plant in frame["plant_source"]]
    components = kmer_components(frame["peptide"].tolist())
    frame["kmer"] = [components[p] for p in frame["peptide"]]
    clusters = identity_clusters(frame["peptide"].tolist())
    frame["identity_cluster"] = [clusters[p] for p in frame["peptide"]]
    return frame.sort_values("peptide").reset_index(drop=True)


def fold_sizes(folds: pd.DataFrame, design: str, *, labelled_only: bool = True) -> pd.DataFrame:
    """Peptides per fold per length stratum, largest fold first."""
    rows = folds[folds["status"] == "threshold"] if labelled_only else folds
    table = (
        rows.pivot_table(
            index=design, columns="stratum", values="peptide", aggfunc="count", fill_value=0
        )
        .reindex(columns=[predict.stratum(n) for n in (2, 3, 4, 8)], fill_value=0)
        .astype(int)
    )
    table["total"] = table.sum(axis=1)
    return table.sort_values("total", ascending=False)


def summary(
    folds: pd.DataFrame, design: str, *, labelled_only: bool = True, holdout: str | None = None
) -> dict[str, object]:
    """What Gate 2 needs to know about a design: fold count, sizes and stratum coverage.

    holdout names the one fold that is held out by design, so its own stratum counts are
    reported rather than the largest fold's.
    """
    sizes = fold_sizes(folds, design, labelled_only=labelled_only)
    strata = [predict.stratum(n) for n in (2, 3, 4, 8)]
    held_out: dict[str, object] = {}
    if holdout is not None and holdout in sizes.index:
        row = {str(name): int(str(value)) for name, value in sizes.loc[holdout].items()}
        held_out = {
            "held_out_fold": holdout,
            "held_out_peptides": row["total"],
            "held_out_by_stratum": {name: row[name] for name in strata},
            "held_out_strata_below_gate_minimum": [
                name for name in strata if row[name] < MIN_HELD_OUT
            ],
        }
    return {
        **held_out,
        "design": design,
        "folds": len(sizes),
        "peptides": int(sizes["total"].sum()),
        "largest_fold": int(sizes["total"].max()) if len(sizes) else 0,
        "singleton_folds": int((sizes["total"] == 1).sum()),
        "by_stratum": {name: int(sizes[name].sum()) for name in strata},
        "folds_with_every_stratum": int((sizes[strata] > 0).all(axis=1).sum()),
        "folds_per_stratum": {name: int((sizes[name] > 0).sum()) for name in strata},
        # The largest a single held-out fold gets in a stratum: Gate 2 reads a stratum only
        # where some held-out fold reaches MIN_HELD_OUT peptides in it.
        "largest_fold_per_stratum": {
            name: int(sizes[name].max()) if len(sizes) else 0 for name in strata
        },
        "strata_no_fold_can_carry": [
            name for name in strata if (int(sizes[name].max()) if len(sizes) else 0) < MIN_HELD_OUT
        ],
        "folds_reaching_gate_minimum": int((sizes["total"] >= MIN_HELD_OUT).sum()),
    }
