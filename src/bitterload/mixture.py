"""Mixture weights: how one gram of substrate protein divides among parent proteins and chains.

The substrate configs fix no composition; it is sampled in the ranking phase. Until then the
default gives each parent protein (UniProt accession) an equal mass share. The mature chains of
one parent protein are equimolar: one copy of each per protein molecule.
"""

from __future__ import annotations

from collections.abc import Mapping

from bitterload import chem
from bitterload.substrate import Chain


def accessions(chains: list[Chain]) -> list[str]:
    """Parent proteins in chain order, each once."""
    return list(dict.fromkeys(chain.accession for chain in chains))


def equal_shares(chains: list[Chain]) -> dict[str, float]:
    names = accessions(chains)
    return {accession: 1.0 / len(names) for accession in names}


def normalised(shares: Mapping[str, float], chains: list[Chain]) -> dict[str, float]:
    """Mass shares for exactly the substrate's parent proteins, scaled to sum to one."""
    names = accessions(chains)
    missing = sorted(set(names) - set(shares))
    unknown = sorted(set(shares) - set(names))
    if missing or unknown:
        raise ValueError(
            f"mass shares must name every parent protein: missing {missing}, "
            f"not in the substrate {unknown}"
        )
    if any(shares[name] < 0 for name in names) or sum(shares.values()) <= 0:
        raise ValueError("mass shares must be non-negative with a positive sum")
    total = sum(shares[name] for name in names)
    return {name: shares[name] / total for name in names}


def chain_umol_per_g(chains: list[Chain], shares: Mapping[str, float]) -> dict[str, float]:
    """µmol of each chain per gram of substrate protein, from the parent proteins' mass shares."""
    shares = normalised(shares, chains)
    protein_mass: dict[str, float] = {}
    for chain in chains:
        mass = chem.peptide_mass(chain.sequence, monoisotopic=False)
        protein_mass[chain.accession] = protein_mass.get(chain.accession, 0.0) + mass
    return {
        chain.chain_id: shares[chain.accession] / protein_mass[chain.accession] * 1e6
        for chain in chains
    }


def h_tot_mmol_per_g(chains: list[Chain], shares: Mapping[str, float]) -> float:
    """Peptide bonds per gram of substrate protein (mmol/g): the mixture's own h_tot.

    Each chain contributes its bonds in proportion to its molar abundance in the mixture, so a
    reported DH converts through this number (digest.cleaved_bond_fraction).
    """
    umol = chain_umol_per_g(chains, shares)
    lengths = {chain.chain_id: chain.length for chain in chains}
    return sum(value * (lengths[chain_id] - 1) for chain_id, value in umol.items()) / 1000.0
