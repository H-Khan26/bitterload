"""Peptide bookkeeping: masses, peptide bonds and molar conversions.

Thresholds are published in µmol/L and the objective divides a molar concentration by a molar
threshold, so everything downstream of digestion counts molecules, not grams.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Residue masses in Da (amino acid minus water): (monoisotopic, average).
RESIDUE_MASS: dict[str, tuple[float, float]] = {
    "G": (57.02146, 57.0513),
    "A": (71.03711, 71.0779),
    "S": (87.03203, 87.0773),
    "P": (97.05276, 97.1152),
    "V": (99.06841, 99.1311),
    "T": (101.04768, 101.1039),
    "C": (103.00919, 103.1429),
    "L": (113.08406, 113.1576),
    "I": (113.08406, 113.1576),
    "N": (114.04293, 114.1026),
    "D": (115.02694, 115.0874),
    "Q": (128.05858, 128.1292),
    "K": (128.09496, 128.1723),
    "E": (129.04259, 129.1140),
    "M": (131.04049, 131.1961),
    "H": (137.05891, 137.1393),
    "F": (147.06841, 147.1739),
    "R": (156.10111, 156.1857),
    "Y": (163.06333, 163.1733),
    "W": (186.07931, 186.2099),
}
WATER_MASS = (18.010565, 18.01528)
AMINO_ACIDS = frozenset(RESIDUE_MASS)

# Free amino acids that taste bitter on their own; exopeptidases release them.
BITTER_FREE_AMINO_ACIDS = frozenset("FYWLIV")

# Side-chain transfer free energies (cal/mol) behind Ney's Q-value. Taken from a secondary
# reproduction (Kuhfeld 2023, Table 2.1, citing Ney 1971 and Tanford 1962); C and A are the
# entries to confirm against the primary table.
NEY_DELTA_F: dict[str, float] = {
    "Q": -100, "N": -10, "G": 0, "C": 0, "S": 40, "T": 440, "H": 500, "D": 540, "E": 550,
    "R": 730, "A": 730, "M": 1300, "K": 1500, "V": 1690, "L": 2420, "P": 2620, "F": 2650,
    "Y": 2870, "I": 2970, "W": 3000,
}  # fmt: skip
Q_BITTER = 1400.0  # above: bitter by Ney's rule
Q_NOT_BITTER = 1300.0  # below: not bitter; between the two the rule makes no call
Q_MASS_CEILING_DA = 6000.0  # the rule's stated domain


def is_canonical(sequence: str) -> bool:
    return bool(sequence) and set(sequence) <= AMINO_ACIDS


def peptide_mass(sequence: str, *, monoisotopic: bool = True) -> float:
    """Mass in Da: the residue masses plus one water for the free termini."""
    index = 0 if monoisotopic else 1
    return sum(RESIDUE_MASS[residue][index] for residue in sequence) + WATER_MASS[index]


def peptide_masses(sequences: pd.Series, *, monoisotopic: bool = False) -> np.ndarray:
    """Masses in Da of many sequences at once, by residue counts; average unless asked otherwise."""
    index = 0 if monoisotopic else 1
    total = np.full(len(sequences), WATER_MASS[index])
    for residue, masses in RESIDUE_MASS.items():
        total += sequences.str.count(residue).to_numpy(dtype=float) * masses[index]
    return total


def bonds_per_gram(sequence: str) -> float:
    """h_tot of one chain: mmol of peptide bonds per gram, from its sequence."""
    return (len(sequence) - 1) / peptide_mass(sequence, monoisotopic=False) * 1000.0


def q_value(sequence: str) -> float:
    """Ney's Q: mean side-chain transfer free energy in cal/mol per residue."""
    return sum(NEY_DELTA_F[residue] for residue in sequence) / len(sequence)


def q_values(sequences: pd.Series) -> np.ndarray:
    """Ney's Q of many sequences at once, by residue counts."""
    total = np.zeros(len(sequences))
    for residue, delta_f in NEY_DELTA_F.items():
        total += sequences.str.count(residue).to_numpy(dtype=float) * delta_f
    return total / sequences.str.len().to_numpy(dtype=float)


def micromolar(mass_mg_per_l: float, sequence: str) -> float:
    """Convert a mass concentration in mg/L to µmol/L."""
    return mass_mg_per_l / peptide_mass(sequence, monoisotopic=False) * 1000.0
