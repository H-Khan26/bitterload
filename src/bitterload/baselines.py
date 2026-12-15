"""Phase 1 baselines: per-treatment numbers that a bitterness ranking is compared against.

Each takes a simulated digest and returns one number: the length-only bitter load (thresholds
from the Kuhfeld et al. 2023 group means), the abundance-weighted Q-value, and the share of cuts
that leave a hydrophobic residue at P1. DH itself and complete digestion are the other two.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bitterload import chem, cleavage, objective, registry
from bitterload.enzymes import Preparation
from bitterload.ruledigest import Digest
from bitterload.substrate import Chain

THRESHOLDS = ("kuhfeld2023-length", "thresholds.csv")
BITTER_P1 = frozenset("FLYWIV")


def length_thresholds(scheme: str = "primary") -> pd.DataFrame:
    """Length bands with a mean bitter threshold in µmol/L; other lengths have none."""
    table = pd.read_csv(registry.require(*THRESHOLDS), comment="#")
    table = table[table["scheme"] == scheme]
    if table.empty:
        raise ValueError(f"no threshold rows for scheme '{scheme}'")
    return table


def length_log10_threshold(peptides: pd.Series, bands: pd.DataFrame) -> pd.Series:
    """log10 mol/L threshold of each distinct peptide by its length; NaN outside the bands."""
    unique = pd.Series(peptides.unique())
    lengths = unique.str.len().to_numpy()
    values = np.full(len(unique), np.nan)
    for band in bands.to_dict(orient="records"):
        inside = (lengths >= band["min_length"]) & (lengths <= band["max_length"])
        values[inside] = np.log10(float(band["threshold_umol_per_l"]) * 1e-6)
    return pd.Series(values, index=unique.to_numpy())


def length_bitter_load(
    peptidome: pd.DataFrame, bands: pd.DataFrame, protein_g_per_l: float
) -> dict[str, float]:
    """Every aggregation in objective.AGGREGATIONS plus the molar fraction left unscored."""
    thresholds = length_log10_threshold(peptidome["peptide"], bands)
    load = objective.bitter_load(peptidome, thresholds, protein_g_per_l=protein_g_per_l)
    row = load.iloc[0]
    names = [*objective.AGGREGATIONS, "molar_fraction_unscored"]
    return {name: float(row[name]) for name in names}


def q_weighted(peptidome: pd.DataFrame) -> float:
    """Molar-weighted Ney Q over peptides of 2+ residues inside the rule's mass ceiling."""
    peptides = peptidome["peptide"]
    inside = (peptides.str.len() >= 2).to_numpy() & (
        chem.peptide_masses(peptides) <= chem.Q_MASS_CEILING_DA
    )
    weights = peptidome["umol_per_g_protein"].to_numpy(dtype=float)[inside]
    if weights.sum() <= 0:
        return float("nan")
    return float((chem.q_values(peptides[inside]) * weights).sum() / weights.sum())


def p1_bitter_fraction(chains: list[Chain], preparation: Preparation, digest: Digest) -> float:
    """Share of the endo cuts made (µmol per gram) that leave F, L, Y, W, I or V at P1.

    Cuts per bond come from digest.site_cuts when the engine supplies them; a chain whose cuts
    are equal at every cut bond, or one without site_cuts, counts p_used per site.
    """
    endo = cleavage.endopeptidases(preparation)
    rows = {row["chain_id"]: row for row in digest.diagnostics.to_dict(orient="records")}
    per_bond = digest.site_cuts or {}
    bitter = total = 0.0
    for chain in chains:
        row = rows[chain.chain_id]
        umol = float(row["umol_per_g_protein"])
        cuts = per_bond.get(chain.chain_id)
        if cuts is None:
            per_site = umol * float(row["p_used"])
            sites = cleavage.sites(chain.sequence, endo)
        else:
            sites = np.flatnonzero(cuts > 0).tolist()
            values = cuts[sites]
            if len(values) and not np.all(values == values[0]):
                bitter_bonds = np.array([chain.sequence[s] in BITTER_P1 for s in sites])
                total += umol * float(values.sum())
                bitter += umol * float(values[bitter_bonds].sum())
                continue
            per_site = umol * (float(values[0]) if len(values) else 0.0)
        total += per_site * len(sites)
        bitter += per_site * sum(chain.sequence[site] in BITTER_P1 for site in sites)
    return bitter / total if total > 0 else float("nan")
