"""Substrates as mixtures of mature chains, built from UniProt feature tables.

A storage protein is not its precursor sequence: signal peptides and propeptides are removed and
the proprotein is cut into chains during seed maturation. Digesting the precursor invents peptides
across junctions that do not exist and misses the real termini. Each substrate config lists
accessions pinned by sequence checksum; the mature chains are the entry's CHAIN features that
contain no other CHAIN feature, or the positions the config gives.
"""

from __future__ import annotations

import json
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from bitterload import chem, paths, registry

UNIPROT_ENTRY = "https://rest.uniprot.org/uniprotkb/{accession}.json"
CACHE = paths.RAW / "uniprot"
CONFIG_DIR = paths.CONFIGS / "substrates"


@dataclass(frozen=True)
class Chain:
    chain_id: str  # "<accession>:<start>-<end>", 1-based inclusive positions in the precursor
    accession: str
    name: str
    protein_class: str  # e.g. legumin, vicilin, glycinin, conglycinin, conglutin_beta, albumin
    start: int
    end: int
    sequence: str
    native_peptide: bool  # already a free peptide in the isolate before any protease acts

    @property
    def length(self) -> int:
        return len(self.sequence)


def load_config(name: str) -> dict:
    return tomllib.loads((CONFIG_DIR / f"{name}.toml").read_text())


def fetch_entry(accession: str, *, refresh: bool = False) -> dict:
    """UniProt entry as JSON, cached under data/raw/uniprot/."""
    cached = CACHE / f"{accession}.json"
    if refresh or not cached.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        registry.download(UNIPROT_ENTRY.format(accession=accession), cached)
    return json.loads(cached.read_text())


def mature_chains(entry: dict, protein: dict) -> list[Chain]:
    """Slice an entry's mature CHAIN features, checking the sequence against the pinned checksum."""
    accession = protein["accession"]
    sequence = entry["sequence"]["value"]
    if entry["sequence"]["md5"] != protein["sequence_md5"]:
        raise ValueError(f"{accession}: sequence differs from the pinned checksum")
    if any(f["type"] == "Non-terminal residue" for f in entry.get("features", [])):
        raise ValueError(f"{accession} is a sequence fragment: its termini are not real")
    native = set(protein.get("native_peptides", ()))
    features = [
        (f["description"], f["location"]["start"]["value"], f["location"]["end"]["value"])
        for f in entry.get("features", [])
        if f["type"] == "Chain"
    ]
    # A chain that spans other chains is the uncleaved proprotein, not a mature chain.
    leaves = [
        (name, start, end)
        for name, start, end in features
        if not any(start <= s and e <= end and (s, e) != (start, end) for _, s, e in features)
    ]
    # Explicit positions in the config take precedence, for entries whose features lack them.
    spans = [(c["name"], c["start"], c["end"]) for c in protein.get("chains", ())] or leaves
    chains = []
    for name, start, end in spans:
        chains.append(
            Chain(
                chain_id=f"{accession}:{start}-{end}",
                accession=accession,
                name=name,
                protein_class=protein["class"],
                start=start,
                end=end,
                sequence=sequence[start - 1 : end],
                native_peptide=name in native,
            )
        )
    if not chains:
        raise ValueError(f"{accession} has no CHAIN features")
    return chains


def names() -> list[str]:
    return sorted(path.stem for path in CONFIG_DIR.glob("*.toml"))


def mass_shares(name: str) -> dict[str, float] | None:
    """Mass share of each parent protein as the config fixes it, or None when it fixes none.

    A config either gives mass_share for every protein or for none; a partial table is an error.
    Shares are mass fractions of substrate protein and need not sum to exactly one:
    mixture.normalised rescales them.
    """
    proteins = load_config(name)["proteins"]
    shares = {p["accession"]: float(p["mass_share"]) for p in proteins if "mass_share" in p}
    if not shares:
        return None
    if len(shares) != len(proteins):
        missing = [p["accession"] for p in proteins if "mass_share" not in p]
        raise ValueError(f"{name}: mass_share is missing for {missing}")
    return shares


def source_files(name: str) -> list[Path]:
    """The cached UniProt entries a substrate is built from, for run records."""
    return [CACHE / f"{protein['accession']}.json" for protein in load_config(name)["proteins"]]


def build(name: str, *, refresh: bool = False) -> list[Chain]:
    """All mature chains of a substrate, in config order."""
    chains: list[Chain] = []
    for protein in load_config(name)["proteins"]:
        chains.extend(mature_chains(fetch_entry(protein["accession"], refresh=refresh), protein))
    return chains


def chain_table(chains: list[Chain]) -> pd.DataFrame:
    """One row per chain with length, average mass, peptide bonds and bonds per gram."""
    rows = []
    for chain in chains:
        mass = chem.peptide_mass(chain.sequence, monoisotopic=False)
        rows.append(
            {
                **asdict(chain),
                "length": chain.length,
                "average_mass": round(mass, 2),
                "peptide_bonds": chain.length - 1,
                "h_tot_mmol_per_g": round(chem.bonds_per_gram(chain.sequence), 3),
            }
        )
    return pd.DataFrame(rows)


def write(name: str, chains: list[Chain]) -> Path:
    """Write chains.fasta and chains.csv under data/processed/substrates/<name>/."""
    directory = paths.PROCESSED / "substrates" / name
    directory.mkdir(parents=True, exist_ok=True)
    fasta = "".join(f">{c.chain_id} {c.protein_class} | {c.name}\n{c.sequence}\n" for c in chains)
    (directory / "chains.fasta").write_text(fasta)
    chain_table(chains).to_csv(directory / "chains.csv", index=False)
    return directory
