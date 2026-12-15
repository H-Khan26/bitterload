"""Digestion contract: substrate chains plus an enzyme preparation in, a peptidome out.

Phase 1 fills this with a rule-level engine (ruledigest.py: uniform probability over an enzyme's
sites); Phase 3 (engine.py) adds site weights, shared exposure, the mechanism factor phi,
sequential stages and the exopeptidase pass, and nulls.py the null digests. All honour the same
contract, so everything downstream is unchanged. mechanism "zipper" means some endo stage
leaves a share phi of the molecules intact (engine.py).

DH bookkeeping: a reported DH is h / h_tot with the study's h_tot convention (7.8 meq/g for soy
by Adler-Nissen), while the chains carry 8.5-9.1 mmol of bonds per gram. cleaved_bond_fraction
converts before any probability is computed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import pandas as pd

from bitterload.enzymes import Preparation
from bitterload.substrate import Chain

MECHANISMS = ("one-by-one", "zipper")


@dataclass(frozen=True)
class DigestSpec:
    substrate: str
    enzyme: str
    dh_percent: float  # as reported by the study
    h_tot_reported: float  # mmol/g behind the reported DH
    mechanism: str = "one-by-one"
    replicates: int = 200
    seed: int = 0


def cleaved_bond_fraction(dh_percent: float, h_tot_reported: float, h_tot_sequence: float) -> float:
    """Fraction of the substrate's own peptide bonds cut at a reported DH."""
    return dh_percent / 100.0 * h_tot_reported / h_tot_sequence


def site_probability(bond_fraction: float, bonds: int, sites: int) -> float:
    """Uniform per-site cleavage probability for one chain; above 1 the DH is out of reach.

    A value above 1 means specific cleavage alone cannot reach the DH on this chain: the real
    hydrolysate got there by non-specific cuts or exopeptidase action. It is reported, not clipped.
    """
    return bond_fraction * bonds / sites if sites else float("inf")


class Digester(Protocol):
    """Anything that turns a spec into rows conforming to schema.PEPTIDOME."""

    def digest(
        self, spec: DigestSpec, chains: list[Chain], preparation: Preparation
    ) -> pd.DataFrame: ...
