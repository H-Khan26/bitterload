"""Amino-acid property scales and titration, for the physicochemical featurisers.

Each scale is a published per-residue table, named by its source so a feature can be traced back
to it. Charge and isoelectric point come from the EMBOSS pK set applied to the free peptide: the
two termini titrate as well as the side chains, which matters at the di- to tetrapeptide lengths
that dominate the threshold tables.
"""

from __future__ import annotations

from bitterload.chem import AMINO_ACIDS

# Kyte & Doolittle, J Mol Biol 1982;157:105-132, Table 2 (hydropathy).
KYTE_DOOLITTLE: dict[str, float] = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5, "G": -0.4,
    "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8,
    "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}  # fmt: skip

# Eisenberg et al., J Mol Biol 1984;179:125-142 (normalised consensus hydrophobicity).
EISENBERG: dict[str, float] = {
    "A": 0.62, "R": -2.53, "N": -0.78, "D": -0.90, "C": 0.29, "Q": -0.85, "E": -0.74, "G": 0.48,
    "H": -0.40, "I": 1.38, "L": 1.06, "K": -1.50, "M": 0.64, "F": 1.19, "P": 0.12, "S": -0.18,
    "T": -0.05, "W": 0.81, "Y": 0.26, "V": 1.08,
}  # fmt: skip

# Hopp & Woods, PNAS 1981;78:3824-3828 (hydrophilicity; opposite sign to the two above).
HOPP_WOODS: dict[str, float] = {
    "A": -0.5, "R": 3.0, "N": 0.2, "D": 3.0, "C": -1.0, "Q": 0.2, "E": 3.0, "G": 0.0,
    "H": -0.5, "I": -1.8, "L": -1.8, "K": 3.0, "M": -1.3, "F": -2.5, "P": 0.0, "S": 0.3,
    "T": -0.4, "W": -3.4, "Y": -2.3, "V": -1.5,
}  # fmt: skip

# Zimmerman et al., J Theor Biol 1968;21:170-201 (bulkiness).
BULKINESS: dict[str, float] = {
    "A": 11.50, "R": 14.28, "N": 12.82, "D": 11.68, "C": 13.46, "Q": 14.45, "E": 13.57,
    "G": 3.40, "H": 13.69, "I": 21.40, "L": 21.40, "K": 15.71, "M": 16.25, "F": 19.80,
    "P": 17.43, "S": 9.47, "T": 15.77, "W": 21.67, "Y": 18.03, "V": 21.57,
}  # fmt: skip

# Zamyatnin, Annu Rev Biophys Bioeng 1984;13:145-165 (residue volume, cubic angstroms).
VOLUME: dict[str, float] = {
    "A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5, "Q": 143.8, "E": 138.4,
    "G": 60.1, "H": 153.2, "I": 166.7, "L": 166.7, "K": 168.6, "M": 162.9, "F": 189.9,
    "P": 112.7, "S": 89.0, "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0,
}  # fmt: skip

# Grantham, Science 1974;185:862-864 (polarity).
POLARITY: dict[str, float] = {
    "A": 8.1, "R": 10.5, "N": 11.6, "D": 13.0, "C": 5.5, "Q": 10.5, "E": 12.3, "G": 9.0,
    "H": 10.4, "I": 5.2, "L": 4.9, "K": 11.3, "M": 5.7, "F": 5.2, "P": 8.0, "S": 9.2,
    "T": 8.6, "W": 5.4, "Y": 6.2, "V": 5.9,
}  # fmt: skip

SCALES: dict[str, dict[str, float]] = {
    "kd": KYTE_DOOLITTLE,
    "eisenberg": EISENBERG,
    "hopp": HOPP_WOODS,
    "bulkiness": BULKINESS,
    "volume": VOLUME,
    "polarity": POLARITY,
}

AROMATIC = frozenset("FWY")
HYDROPHOBIC = frozenset("AVILMFWC")  # Kyte-Doolittle positive, plus the two large aromatics

# EMBOSS iep pK values: side chains, then the free alpha-amino and alpha-carboxyl termini.
SIDE_CHAIN_PK: dict[str, float] = {
    "C": 8.5, "D": 3.9, "E": 4.1, "H": 6.5, "K": 10.8, "R": 12.5, "Y": 10.1,
}  # fmt: skip
N_TERMINUS_PK = 8.6
C_TERMINUS_PK = 3.6
CATIONIC = frozenset("KRH")  # protonated form carries the charge
ANIONIC = frozenset("CDEY")  # deprotonated form carries the charge

REFERENCE_PH = 7.0
# The pI search runs past pH 14 on purpose. A peptide of many arginines or lysines still carries a
# net positive charge at pH 14, and clipping every such peptide to 14.0 would collapse them onto
# one value; extrapolating the titration keeps the feature distinct and monotone, at the cost of a
# number above the physiological range.
PI_SEARCH_RANGE = (0.0, 20.0)

assert set(KYTE_DOOLITTLE) == AMINO_ACIDS
assert all(set(scale) == AMINO_ACIDS for scale in SCALES.values())


def scale_mean(sequence: str, scale: dict[str, float]) -> float:
    """Mean of a residue scale over the sequence."""
    return sum(scale[residue] for residue in sequence) / len(sequence)


def net_charge(sequence: str, ph: float = REFERENCE_PH) -> float:
    """Net charge of the free peptide at a pH, by Henderson-Hasselbalch on every titratable group.

    Both termini are included once each; side chains are counted by residue occurrence.
    """
    charge = 1.0 / (1.0 + 10.0 ** (ph - N_TERMINUS_PK))
    charge -= 1.0 / (1.0 + 10.0 ** (C_TERMINUS_PK - ph))
    for residue in sequence:
        pk = SIDE_CHAIN_PK.get(residue)
        if pk is None:
            continue
        if residue in CATIONIC:
            charge += 1.0 / (1.0 + 10.0 ** (ph - pk))
        else:
            charge -= 1.0 / (1.0 + 10.0 ** (pk - ph))
    return charge


def isoelectric_point(sequence: str, *, tolerance: float = 1e-4) -> float:
    """pH where net_charge is zero, by bisection over PI_SEARCH_RANGE.

    net_charge decreases monotonically in pH, so the root is unique and bisection cannot miss it.
    A sequence whose charge does not change sign inside the range returns that end of the range.
    """
    low, high = PI_SEARCH_RANGE
    while high - low > tolerance:
        middle = 0.5 * (low + high)
        if net_charge(sequence, middle) > 0.0:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)
