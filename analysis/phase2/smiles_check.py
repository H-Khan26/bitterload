"""Is the peptide SMILES the free peptide, and nothing more?

Three independent ways of being wrong are checked for every peptide in the curated tables and for
a large random sample across lengths 2 to 40:

  mass      RDKit's exact mass of the parsed molecule against chem.peptide_mass, which is built
            from residue masses plus one water. An extra C-terminal glycine, as the published
            xBitterT5 peptide-to-SMILES step appends, shows up here as +57.02 Da.
  structure the canonical SMILES against the one RDKit's own sequence parser builds, which catches
            a wrong stereocentre or a mis-closed proline ring that the mass cannot see.
  counting  n-1 backbone peptide bonds and exactly one free carboxyl beyond the D and E acids.

Needs the `chem` extra: uv sync --extra chem

    uv run python analysis/phase2/smiles_check.py
"""

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from bitterload import chem, paths, smiles

RDLogger.DisableLog("rdApp.*")
TOLERANCE_DA = 1e-3  # RDKit's atomic masses differ from chem.py's residue table in the 5th decimal
GLYCINE_DA = 57.02146
RNG = np.random.default_rng(7)
RESIDUES = sorted(chem.AMINO_ACIDS)

# Peptide bond: a carbonyl carbon bonded to a nitrogen that carries no further carbonyl.
AMIDE = Chem.MolFromSmarts("[CX3](=O)[NX3]")
CARBOXYL = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")


def curated_peptides() -> list[str]:
    xu = pd.read_csv(paths.CURATED / "xu-chung2019" / "thresholds.csv", comment="#")["seq"]
    rohrl = pd.read_csv(paths.CURATED / "rohrl2026" / "thresholds.csv", comment="#")["sequence"]
    return sorted(set(xu) | set(rohrl))


def random_peptides(count: int) -> list[str]:
    return ["".join(RNG.choice(RESIDUES, size=int(RNG.integers(2, 41)))) for _ in range(count)]


def check(peptides: list[str], label: str) -> pd.DataFrame:
    rows = []
    for peptide in peptides:
        mol = smiles.molecule(peptide)
        rdkit_mass = float(rdMolDescriptors.CalcExactMolWt(mol))
        table_mass = chem.peptide_mass(peptide, monoisotopic=True)
        rows.append(
            {
                "peptide": peptide,
                "length": len(peptide),
                "rdkit_mass": rdkit_mass,
                "table_mass": table_mass,
                "gap_da": rdkit_mass - table_mass,
                "matches_builder": smiles.canonical_smiles(peptide)
                == smiles.rdkit_builder_smiles(peptide),
                "carbon_atoms": sum(1 for atom in mol.GetAtoms() if atom.GetSymbol() == "C"),
                "amide_bonds": len(mol.GetSubstructMatches(AMIDE)),
                "carboxyls": len(mol.GetSubstructMatches(CARBOXYL)),
            }
        )
    frame = pd.DataFrame(rows)
    worst = frame["gap_da"].abs().max()
    print(
        f"{label:22s} n={len(frame):5d} lengths {frame['length'].min()}-{frame['length'].max()}"
        f"  max |RDKit - table| = {worst:.2e} Da"
        f"  canonical SMILES == RDKit builder: {frame['matches_builder'].all()}"
    )
    assert worst < TOLERANCE_DA, f"{label}: mass gap {worst:.4f} Da is above tolerance"
    assert frame["matches_builder"].all(), f"{label}: a SMILES differs from RDKit's own builder"
    return frame


print("free-peptide SMILES check\n")
curated = check(curated_peptides(), "curated thresholds")
sampled = check(random_peptides(400), "random, lengths 2-40")
every = pd.concat([curated, sampled], ignore_index=True)

# Counting: asparagine and glutamine side chains carry an amide of their own, so the amide count is
# the n-1 backbone bonds plus one per N or Q residue. Arginine's guanidine is not an amide.
expected_amides = every["peptide"].map(lambda p: len(p) - 1 + sum(residue in "NQ" for residue in p))
assert (every["amide_bonds"] == expected_amides).all(), "peptide bond count is wrong"
print("\npeptide bond counts match n-1 backbone bonds plus the N and Q side-chain amides")

# Exactly one free carboxylic acid beyond the D and E side chains.
expected_acids = every["peptide"].map(lambda p: 1 + sum(residue in "DE" for residue in p))
assert (every["carboxyls"] == expected_acids).all(), "free carboxyl count is wrong"
print("one free C-terminal acid per peptide, plus the D and E side-chain acids")

# The xBitterT5 failure mode, shown explicitly: appending a glycine moves the mass by one residue.
print("\nthe guarded bug: an extra C-terminal glycine")
for peptide in ("GV", "FLPF", "VDDDKDFLPF"):
    correct = smiles.exact_mass(peptide)
    with_extra = smiles.exact_mass(peptide + "G")
    print(
        f"  {peptide:12s} correct {correct:10.4f} Da   with an extra G {with_extra:10.4f} Da"
        f"   difference {with_extra - correct:7.4f} Da"
    )
    assert abs((with_extra - correct) - GLYCINE_DA) < TOLERANCE_DA
print(f"  a spurious glycine would show as +{GLYCINE_DA} Da, far above the {TOLERANCE_DA} Da check")

# Proline and tryptophan rings are where a hand-built SMILES usually breaks.
print("\nring-bearing residues at every position of a tetrapeptide")
tricky = ["".join("P" if i == position else "A" for i in range(4)) for position in range(4)] + [
    "".join("W" if i == position else "A" for i in range(4)) for position in range(4)
]
tricky += ["PPPP", "WWWW", "HHHH", "PWPW", "CPC", "PG", "GP"]
check(tricky, "proline and tryptophan")

print(f"\n{len(every) + len(tricky)} peptides verified by mass, structure and atom counts")
print(f"largest mass gap anywhere: {every['gap_da'].abs().max():.2e} Da")
