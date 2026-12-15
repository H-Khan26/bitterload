"""Peptide release along a hydrolysis: curated tables and their cross-table checks.

Each dataset directory holds conditions, peptides, proteins, sites and quality tables
(contracts in schema.py). Peptide positions refer to the mature sequences in proteins.csv,
so a slip in a position or a variant shows up as a sequence mismatch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from bitterload import paths, schema

DATASETS = ("butre2014", "vreeke2023-pepsin", "vreeke2023-chymotrypsin", "vreeke2022-trypsin")
TABLES = {
    "conditions": schema.THESIS_CONDITIONS,
    "peptides": schema.THESIS_PEPTIDES,
    "proteins": schema.THESIS_PROTEINS,
    "sites": schema.THESIS_SITES,
    "quality": schema.THESIS_QUALITY,
}


def path(dataset: str, table: str) -> Path:
    return paths.CURATED / dataset / f"{table}.csv"


def load(dataset: str, table: str) -> pd.DataFrame:
    return schema.read_csv(path(dataset, table), TABLES[table])


def _variant(value: Any) -> str:
    return "" if pd.isna(value) else str(value)


def _mature(proteins: pd.DataFrame) -> dict[tuple[str, str], str]:
    """(protein, variant) -> sequence, with variant "" for each protein's default variant."""
    found: dict[tuple[str, str], str] = {}
    for row in proteins.to_dict("records"):
        found[(str(row["protein"]), str(row["variant"]))] = str(row["sequence"])
        if bool(row["default_variant"]):
            found[(str(row["protein"]), "")] = str(row["sequence"])
    return found


def problems(dataset: str) -> list[str]:
    """Contract and cross-table problems of one dataset; empty when it conforms."""
    frames = {}
    found = []
    for name, table in TABLES.items():
        frame = pd.read_csv(path(dataset, name), comment="#")
        found += [f"{dataset}/{p}" for p in schema.problems(frame, table)]
        frames[name] = frame
    if found:
        return found

    conditions, peptides, proteins = frames["conditions"], frames["peptides"], frames["proteins"]
    if proteins.groupby("protein")["default_variant"].sum().ne(1).any():
        found.append(f"{dataset}/proteins: each protein needs exactly one default variant")
    if not set(peptides["sample_id"]) <= set(conditions["sample_id"]):
        found.append(f"{dataset}/peptides: unknown sample_id")
    if not set(frames["sites"]["series_id"]) <= set(conditions["series_id"]):
        found.append(f"{dataset}/sites: unknown series_id")

    if (conditions["dh_percent"].isna() & conditions["time_s"].isna()).any():
        found.append(f"{dataset}/conditions: a sample with neither DH nor time")

    quantified = peptides["status"].eq("quantified")
    has_value = peptides["concentration_um"].notna()
    if (quantified != has_value).any():
        found.append(f"{dataset}/peptides: a value without status quantified, or the reverse")
    if (peptides["concentration_um"] < 0).any():
        found.append(f"{dataset}/peptides: negative concentration")

    mature = _mature(proteins)
    bad = set()
    distinct = peptides.drop_duplicates(["protein", "variant", "start", "end", "sequence"])
    for row in distinct.to_dict("records"):
        protein, variant = str(row["protein"]), _variant(row["variant"])
        start, end = int(row["start"]), int(row["end"])
        sequence = mature.get((protein, variant))
        if sequence is None or not 1 <= start <= end <= len(sequence):
            bad.add(f"{protein}[{start}-{end}]{variant} outside its mature sequence")
        elif sequence[start - 1 : end] != row["sequence"]:
            bad.add(f"{protein}[{start}-{end}]{variant} sequence differs from its positions")
    found += [f"{dataset}/peptides: {b}" for b in sorted(bad)]

    sites = frames["sites"].drop_duplicates(["protein", "variant", "p1_position", "p1_residue"])
    for row in sites.to_dict("records"):
        sequence = mature.get((str(row["protein"]), _variant(row["variant"])), "")
        position = int(row["p1_position"])
        if not 1 <= position <= len(sequence) or sequence[position - 1] != row["p1_residue"]:
            found.append(f"{dataset}/sites: {row['protein']} {row['p1_residue']}{position}")
    return found
