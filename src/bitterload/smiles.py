"""Peptide SMILES and Morgan fingerprint counts.

The SMILES is assembled from per-residue backbone fragments and closed with a single terminal
oxygen, so a peptide of n residues has exactly n alpha carbons and one free carboxyl. The published
xBitterT5 peptide-to-SMILES step appends an extra C-terminal glycine; the mass check in
analysis/phase2/smiles_check.py exists to catch that class of error here, by comparing RDKit's
exact mass with chem.peptide_mass and the canonical SMILES with RDKit's own peptide builder.

RDKit is in the optional `chem` extra and is imported inside the fingerprint functions only.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from bitterload.chem import AMINO_ACIDS

# Side-chain SMILES hanging off the alpha carbon; ring numbers open and close within one residue,
# so they can be reused by the next. Glycine has no side chain and proline closes onto its N.
SIDE_CHAIN: dict[str, str] = {
    "A": "C",
    "C": "CS",
    "D": "CC(=O)O",
    "E": "CCC(=O)O",
    "F": "Cc1ccccc1",
    "H": "Cc1c[nH]cn1",
    "I": "[C@@H](C)CC",
    "K": "CCCCN",
    "L": "CC(C)C",
    "M": "CCSC",
    "N": "CC(N)=O",
    "Q": "CCC(N)=O",
    "R": "CCCNC(N)=N",
    "S": "CO",
    "T": "[C@@H](C)O",
    "V": "C(C)C",
    "W": "Cc1c[nH]c2ccccc12",
    "Y": "Cc1ccc(O)cc1",
}
GLYCINE_FRAGMENT = "NCC(=O)"
PROLINE_FRAGMENT = "N1CCC[C@H]1C(=O)"

MORGAN_RADIUS = 2
MORGAN_BITS = 2048


def residue_fragment(residue: str) -> str:
    """Backbone fragment of one L-residue: amide nitrogen, alpha carbon, carbonyl."""
    if residue == "G":
        return GLYCINE_FRAGMENT
    if residue == "P":
        return PROLINE_FRAGMENT
    return f"N[C@@H]({SIDE_CHAIN[residue]})C(=O)"


def peptide_smiles(sequence: str) -> str:
    """SMILES of the free peptide: free alpha-amino group, free acid, and no extra residue."""
    if not sequence or not set(sequence) <= AMINO_ACIDS:
        raise ValueError(f"not a canonical peptide: {sequence!r}")
    return "".join(residue_fragment(residue) for residue in sequence) + "O"


def _generator() -> Any:
    from rdkit.Chem import rdFingerprintGenerator  # noqa: PLC0415

    return rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_BITS)


def molecule(sequence: str) -> Any:
    """RDKit molecule of the free peptide, from this module's SMILES."""
    from rdkit import Chem  # noqa: PLC0415

    smiles = peptide_smiles(sequence)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse the SMILES built for {sequence!r}: {smiles}")
    return mol


def exact_mass(sequence: str) -> float:
    """Monoisotopic mass of the built molecule, for the check against chem.peptide_mass."""
    from rdkit.Chem import rdMolDescriptors  # noqa: PLC0415

    return float(rdMolDescriptors.CalcExactMolWt(molecule(sequence)))


def canonical_smiles(sequence: str) -> str:
    from rdkit import Chem  # noqa: PLC0415

    return str(Chem.MolToSmiles(molecule(sequence)))


def rdkit_builder_smiles(sequence: str) -> str:
    """Canonical SMILES from RDKit's own sequence parser, as an independent reference."""
    from rdkit import Chem  # noqa: PLC0415

    mol = Chem.MolFromSequence(sequence)
    if mol is None:
        raise ValueError(f"RDKit's sequence parser rejected {sequence!r}")
    return str(Chem.MolToSmiles(mol))


def morgan_counts(peptides: Sequence[str]) -> np.ndarray:
    """Folded Morgan/ECFP4 count vectors, one row per peptide."""
    generator = _generator()
    values = np.zeros((len(peptides), MORGAN_BITS), dtype=np.float32)
    for row, sequence in enumerate(peptides):
        counts = generator.GetCountFingerprint(molecule(sequence))
        for bit, count in counts.GetNonzeroElements().items():
            values[row, bit] = count
    return values
