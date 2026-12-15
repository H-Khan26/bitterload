"""Measured peptidomes: a MaxQuant peptide table turned into one row per peptide per sample.

A measured peptidome is not a simulated one. Mass spectrometry gives a relative abundance that
depends on how a peptide ionises, so these rows carry an intensity and its share of the sample
(schema.MEASURED_PEPTIDOME), never µmol per gram. Gate 3 compares shape, not concentration:
abundance-weighted length distributions and terminal residue frequencies.

Rules applied when the table is built, each visible in the output:
  reverse hits        rows with Reverse = "+" are dropped (decoys, not peptides)
  contaminants        rows with Potential contaminant = "+" are dropped
  several proteins    the MaxQuant leading razor protein fixes the coordinates and the flanking
                      residues; the row is kept once and protein_count records how many proteins
                      the peptide maps to, so an analysis can require protein_count == 1
  zero intensity      a peptide not quantified in a sample has no row for that sample; a sample's
                      intensity shares therefore sum to one over the peptides it quantified
  protein termini     a terminus that is the protein's own N- or C-terminus is no enzyme cut:
                      the outer residue is empty and n_term_is_protein_terminus or
                      c_term_is_protein_terminus is true. Specificity statistics drop those sides
  unknown residues    a flanking residue outside the twenty canonical codes (MaxQuant writes X)
                      is kept as reported and dropped from residue statistics

Detectability is the identified length and mass range, per sample in the summary and dataset-wide
in the peptidome config, re-checked on every build. Its outer limits can be search settings
(MaxQuant's minimum peptide length and maximum peptide mass); the config says which.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from bitterload import chem, enzymes, paths, registry, schema, substrate

CONFIG_DIR = paths.CONFIGS / "peptidomes"
OUTPUT_DIR = paths.PROCESSED / "peptidomes"
INTENSITY_PREFIX = "Intensity "
CANONICAL = frozenset(chem.AMINO_ACIDS)
CARBAMIDOMETHYL_DA = 57.021464  # fixed cysteine modification in the search
MASS_TOLERANCE_DA = 1e-3  # reported and computed masses differ in the fourth decimal

RAW_COLUMNS = (
    "Sequence",
    "Length",
    "Mass",
    "Proteins",
    "Leading razor protein",
    "Start position",
    "End position",
    "Amino acid before",
    "Amino acid after",
    "Reverse",
    "Potential contaminant",
)


@dataclass(frozen=True)
class Sample:
    sample: str  # suffix of the Intensity column in the MaxQuant table
    enzyme: str  # key in configs/enzymes.toml
    dose_percent: float
    dh_percent: float


@dataclass(frozen=True)
class Detectable:
    """The range mass spectrometry actually identified, as data read off a measured peptidome."""

    min_length: int
    max_length: int
    min_mass_da: float
    max_mass_da: float

    def contains(self, length: int, mass_da: float) -> bool:
        return (
            self.min_length <= length <= self.max_length
            and self.min_mass_da <= mass_da <= self.max_mass_da
        )


def names() -> list[str]:
    return sorted(path.stem for path in CONFIG_DIR.glob("*.toml"))


def load_config(name: str) -> dict:
    return tomllib.loads((CONFIG_DIR / f"{name}.toml").read_text())


def samples(config: dict) -> list[Sample]:
    return [Sample(**entry) for entry in config["samples"]]


def detectable(config: dict) -> Detectable:
    limits = config["detectable"]
    return Detectable(
        min_length=int(limits["min_length"]),
        max_length=int(limits["max_length"]),
        min_mass_da=float(limits["min_mass_da"]),
        max_mass_da=float(limits["max_mass_da"]),
    )


def read_maxquant(path: Path, sample_names: list[str]) -> pd.DataFrame:
    """The MaxQuant peptide table with only the columns that are used, reverse hits dropped."""
    columns = [*RAW_COLUMNS, *(INTENSITY_PREFIX + name for name in sample_names)]
    frame = pd.read_csv(path, sep="\t", low_memory=False, usecols=columns)
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")
    return frame


def _protein_count(proteins: pd.Series) -> pd.Series:
    """Proteins a peptide maps to; an empty field means the leading razor protein alone."""
    counted = proteins.fillna("").str.count(";") + 1
    return counted.where(proteins.notna(), 1).astype(int)


def build(name: str, *, path: Path | None = None) -> pd.DataFrame:
    """One row per peptide per sample, in sample order then descending intensity."""
    config = load_config(name)
    entries = samples(config)
    source = path or registry.require(config["raw_dataset"], config["peptides_file"])
    raw = read_maxquant(source, [entry.sample for entry in entries])
    kept = raw[raw["Reverse"].isna() & raw["Potential contaminant"].isna()].copy()
    if kept["Start position"].isna().any():
        raise ValueError(f"{name}: peptides without a position in the leading razor protein")

    base = pd.DataFrame(
        {
            "peptide": kept["Sequence"].astype(str),
            "length": kept["Length"].astype(int),
            "mass_da": kept["Mass"].astype(float),
            "leading_protein": kept["Leading razor protein"].astype(str),
            "protein_count": _protein_count(kept["Proteins"]),
            "start": kept["Start position"].astype(int),
            "end": kept["End position"].astype(int),
            "n_term_p1": kept["Amino acid before"].astype(str),
            "c_term_p1_prime": kept["Amino acid after"].astype(str),
        }
    )
    base["n_term_is_protein_terminus"] = base["n_term_p1"] == "-"
    base["c_term_is_protein_terminus"] = base["c_term_p1_prime"] == "-"
    base.loc[base["n_term_is_protein_terminus"], "n_term_p1"] = ""
    base.loc[base["c_term_is_protein_terminus"], "c_term_p1_prime"] = ""
    base["n_term_p1_prime"] = base["peptide"].str[0]
    base["c_term_p1"] = base["peptide"].str[-1]

    frames = []
    for entry in entries:
        intensity = kept[INTENSITY_PREFIX + entry.sample].astype(float).to_numpy()
        present = intensity > 0
        rows = base[present].copy()
        rows["dataset"] = name
        rows["sample"] = entry.sample
        rows["enzyme"] = entry.enzyme
        rows["dose_percent"] = entry.dose_percent
        rows["dh_percent"] = entry.dh_percent
        rows["intensity"] = intensity[present]
        rows["intensity_share"] = rows["intensity"] / rows["intensity"].sum()
        # Peptide breaks ties so the row order is the same on every machine.
        frames.append(rows.sort_values(["intensity", "peptide"], ascending=[False, True]))
    frame = pd.concat(frames, ignore_index=True)
    ordered = [column.name for column in schema.MEASURED_PEPTIDOME.columns]
    return schema.validate(frame[ordered], schema.MEASURED_PEPTIDOME)


def observed_range(frame: pd.DataFrame) -> Detectable:
    """The length and mass range a measured peptidome actually covers."""
    return Detectable(
        min_length=int(frame["length"].min()),
        max_length=int(frame["length"].max()),
        min_mass_da=float(frame["mass_da"].min()),
        max_mass_da=float(frame["mass_da"].max()),
    )


def range_problems(frame: pd.DataFrame, limits: Detectable) -> list[str]:
    """Where the committed detectable range disagrees with the data it was read from."""
    observed = observed_range(frame)
    found = []
    for field in ("min_length", "max_length"):
        if getattr(observed, field) != getattr(limits, field):
            found.append(
                f"{field}: config {getattr(limits, field)}, data {getattr(observed, field)}"
            )
    for field in ("min_mass_da", "max_mass_da"):
        if abs(getattr(observed, field) - getattr(limits, field)) > MASS_TOLERANCE_DA:
            found.append(
                f"{field}: config {getattr(limits, field)}, data {getattr(observed, field)}"
            )
    return found


def filter_detectable(peptidome: pd.DataFrame, limits: Detectable) -> pd.DataFrame:
    """Keep the rows of a simulated peptidome that fall in the measured detectable range.

    Takes any table with a `peptide` column (schema.PEPTIDOME included) and compares monoisotopic
    masses with every cysteine carbamidomethylated, the masses MaxQuant reports.
    """
    peptides = peptidome["peptide"].astype(str)
    length = peptides.str.len().to_numpy()
    mass = chem.peptide_masses(peptides, monoisotopic=True)
    mass += peptides.str.count("C").to_numpy(dtype=float) * CARBAMIDOMETHYL_DA
    keep = (
        (length >= limits.min_length)
        & (length <= limits.max_length)
        & (mass >= limits.min_mass_da - MASS_TOLERANCE_DA)
        & (mass <= limits.max_mass_da + MASS_TOLERANCE_DA)
    )
    return peptidome[keep]


def _weighted_quantile(values: pd.Series, weights: pd.Series, q: float) -> float:
    """The smallest value whose cumulative weight share reaches q."""
    order = values.sort_values().index
    sorted_values = values.loc[order].to_numpy()
    cumulative = (weights.loc[order].cumsum() / weights.sum()).to_numpy()
    position = int(cumulative.searchsorted(q))
    return float(sorted_values[min(position, len(sorted_values) - 1)])


def sample_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Per sample: size, how concentrated the intensity is, and length and mass distributions."""
    rows = []
    for (sample,), group in frame.groupby(["sample"], sort=False):
        weight = group["intensity_share"]
        length = group["length"]
        ordered = weight.sort_values(ascending=False)
        rows.append(
            {
                "sample": sample,
                "enzyme": group["enzyme"].iloc[0],
                "dose_percent": group["dose_percent"].iloc[0],
                "dh_percent": group["dh_percent"].iloc[0],
                "peptides": len(group),
                "intensity_total": group["intensity"].sum(),
                "top1_intensity_share": float(ordered.iloc[0]),
                "top10_intensity_share": float(ordered.head(10).sum()),
                "top100_intensity_share": float(ordered.head(100).sum()),
                "peptides_for_half_the_intensity": int((ordered.cumsum() < 0.5).sum() + 1),
                "unique_protein_share": float((group["protein_count"] == 1).mean()),
                "unique_protein_intensity_share": float(weight[group["protein_count"] == 1].sum()),
                "length_mean": float(length.mean()),
                "length_median": float(length.median()),
                "length_min": int(length.min()),
                "length_max": int(length.max()),
                "length_mean_weighted": float((length * weight).sum()),
                "length_median_weighted": _weighted_quantile(length, weight, 0.5),
                "length_p05_weighted": _weighted_quantile(length, weight, 0.05),
                "length_p95_weighted": _weighted_quantile(length, weight, 0.95),
                "mass_min_da": float(group["mass_da"].min()),
                "mass_max_da": float(group["mass_da"].max()),
                "n_term_protein_terminus_share": float(group["n_term_is_protein_terminus"].mean()),
                "c_term_protein_terminus_share": float(group["c_term_is_protein_terminus"].mean()),
                "n_term_protein_terminus_intensity_share": float(
                    weight[group["n_term_is_protein_terminus"]].sum()
                ),
                "c_term_protein_terminus_intensity_share": float(
                    weight[group["c_term_is_protein_terminus"]].sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def length_distribution(frame: pd.DataFrame) -> pd.DataFrame:
    """Per sample and length: the unweighted and intensity-weighted share."""
    grouped = frame.groupby(["sample", "length"], sort=True)
    table = grouped.agg(peptides=("peptide", "size"), intensity_share=("intensity_share", "sum"))
    table = table.reset_index()
    sizes = table.groupby("sample")["peptides"].transform("sum")
    table["count_share"] = table["peptides"] / sizes
    return table


def terminal_residues(frame: pd.DataFrame) -> pd.DataFrame:
    """Per sample, terminus and position: residue frequencies, unweighted and weighted.

    Protein termini and non-canonical residues are left out: neither is an enzyme cut this
    project can score.
    """
    rows = []
    positions = (
        ("n_term", "p1", "n_term_p1", "n_term_is_protein_terminus"),
        ("n_term", "p1_prime", "n_term_p1_prime", "n_term_is_protein_terminus"),
        ("c_term", "p1", "c_term_p1", "c_term_is_protein_terminus"),
        ("c_term", "p1_prime", "c_term_p1_prime", "c_term_is_protein_terminus"),
    )
    for sample, group in frame.groupby("sample", sort=False):
        for terminus, position, column, terminus_flag in positions:
            cuts = group[~group[terminus_flag] & group[column].isin(CANONICAL)]
            weight = cuts["intensity_share"] / cuts["intensity_share"].sum()
            counts = cuts[column].value_counts(normalize=True)
            weighted = weight.groupby(cuts[column]).sum()
            for residue in sorted(set(counts.index) | set(weighted.index)):
                rows.append(
                    {
                        "sample": sample,
                        "enzyme": group["enzyme"].iloc[0],
                        "terminus": terminus,
                        "position": position,
                        "residue": residue,
                        "cuts": int((cuts[column] == residue).sum()),
                        "count_share": float(counts.get(residue, 0.0)),
                        "intensity_share": float(weighted.get(residue, 0.0)),
                    }
                )
    return pd.DataFrame(rows)


def _rule_residues(frame: pd.DataFrame, terminus: str) -> dict[str, pd.Series]:
    """The residues around one cut that a measured row shows; P2 and P2' are side-dependent."""
    empty = pd.Series("", index=frame.index)
    if terminus == "n_term":
        # The residue before P1 is outside the peptide and is not reported.
        return {
            "p1": frame["n_term_p1"],
            "p2": empty,
            "p1_prime": frame["n_term_p1_prime"],
            "p2_prime": frame["peptide"].str[1],
        }
    return {
        "p1": frame["c_term_p1"],
        "p2": frame["peptide"].str[-2],
        "p1_prime": frame["c_term_p1_prime"],
        "p2_prime": empty,
    }


def specificity(frame: pd.DataFrame, preparations: dict[str, enzymes.Preparation]) -> pd.DataFrame:
    """How far each sample's observed cuts follow the starting rule of its own preparation.

    One row per sample, endopeptidase component and terminus. A cut counts as following the rule
    when every rule key the row can show holds; keys the row cannot show (P2 at an N-terminal cut,
    P2' at a C-terminal cut) are treated as satisfied, and `keys_unknown` names them, so a share
    is an upper bound whenever that column is not empty. Sides that are protein termini are left
    out, since the protein was not cut there.
    """
    rows = []
    for sample, group in frame.groupby("sample", sort=False):
        preparation = preparations[group["enzyme"].iloc[0]]
        for component in preparation.components:
            if component.is_exo:
                continue
            for terminus in ("n_term", "c_term"):
                cuts = group[~group[f"{terminus}_is_protein_terminus"]]
                residues = _rule_residues(cuts, terminus)
                unknown = sorted(
                    key
                    for key in component.rule
                    if key.removeprefix("block_") in residues
                    and (residues[key.removeprefix("block_")] == "").all()
                )
                match = pd.Series(True, index=cuts.index)
                for key in ("p1", "p2", "p1_prime"):
                    if key in component.rule:
                        values = residues[key]
                        match &= (values == "") | values.isin(set(component.rule[key]))
                for key in ("block_p1_prime", "block_p2_prime"):
                    if key in component.rule:
                        values = residues[key.removeprefix("block_")]
                        match &= (values == "") | ~values.isin(set(component.rule[key]))
                weight = cuts["intensity_share"] / cuts["intensity_share"].sum()
                rows.append(
                    {
                        "sample": sample,
                        "enzyme": preparation.key,
                        "component": component.name,
                        "rule": ", ".join(f"{k}={v}" for k, v in sorted(component.rule.items())),
                        "terminus": terminus,
                        "cuts": len(cuts),
                        "match_share": float(match.mean()) if len(cuts) else float("nan"),
                        "match_intensity_share": float(weight[match].sum()) if len(cuts) else 0.0,
                        "keys_unknown": ", ".join(unknown),
                    }
                )
    return pd.DataFrame(rows)


def leading_protein_shares(frame: pd.DataFrame) -> pd.DataFrame:
    """Per leading razor protein: share of identified intensity overall and per sample."""
    overall = frame.groupby("leading_protein")["intensity"].sum()
    overall = (overall / overall.sum()).rename("intensity_share")
    per_sample = frame.pivot_table(
        index="leading_protein", columns="sample", values="intensity_share", aggfunc="sum"
    ).fillna(0.0)
    table = pd.concat([overall, per_sample], axis=1).sort_values("intensity_share", ascending=False)
    table.index.name = "leading_protein"
    return table.reset_index()


def substrate_classes(frame: pd.DataFrame, substrate_name: str) -> pd.DataFrame:
    """Per sample and protein class: the share of identified intensity the substrate explains.

    A leading protein the substrate config does not name falls in the class "not_in_substrate".
    Peptides mapped to a substrate accession but lying partly outside its mature chain (the signal
    peptide or a propeptide, which the isolate should not contain) are counted separately, since
    the simulated peptidome cannot contain them.
    """
    chains = substrate.build(substrate_name)
    protein_class = {chain.accession: chain.protein_class for chain in chains}
    bounds: dict[str, tuple[int, int]] = {}
    for chain in chains:
        low, high = bounds.get(chain.accession, (chain.start, chain.end))
        bounds[chain.accession] = (min(low, chain.start), max(high, chain.end))

    rows = []
    for sample, group in frame.groupby("sample", sort=False):
        classes = group["leading_protein"].map(protein_class).fillna("not_in_substrate")
        inside = pd.Series(False, index=group.index)
        for accession, (low, high) in bounds.items():
            on = group["leading_protein"] == accession
            inside |= on & (group["start"] >= low) & (group["end"] <= high)
        for name, shares in group["intensity_share"].groupby(classes, sort=True):
            in_class = classes == name
            rows.append(
                {
                    "sample": sample,
                    "enzyme": group["enzyme"].iloc[0],
                    "protein_class": name,
                    "peptides": int(in_class.sum()),
                    "count_share": float(in_class.mean()),
                    "intensity_share": float(shares.sum()),
                    "outside_mature_chain_intensity_share": float(
                        group.loc[
                            in_class & ~inside & (name != "not_in_substrate"), "intensity_share"
                        ].sum()
                    ),
                }
            )
    return pd.DataFrame(rows)


def summarise(name: str, frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Every descriptive table of a measured peptidome, keyed by output file name."""
    config = load_config(name)
    preparations = enzymes.load()
    tables = {
        "samples": sample_summary(frame),
        "length_distribution": length_distribution(frame),
        "terminal_residues": terminal_residues(frame),
        "specificity": specificity(frame, preparations),
        "leading_proteins": leading_protein_shares(frame),
    }
    if config.get("substrate"):
        tables["substrate_classes"] = substrate_classes(frame, config["substrate"])
    return tables


def write(name: str, frame: pd.DataFrame) -> Path:
    """Write the measured peptidome to data/processed/peptidomes/<name>/peptides.csv."""
    directory = OUTPUT_DIR / name
    directory.mkdir(parents=True, exist_ok=True)
    frame.to_csv(directory / "peptides.csv", index=False)
    frame.to_parquet(directory / "peptides.parquet", index=False)
    return directory


def read(name: str) -> pd.DataFrame:
    """Read a built measured peptidome back, validated against its contract."""
    path = OUTPUT_DIR / name / "peptides.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `bitterload peptidome build {name}`")
    return schema.validate(pd.read_parquet(path), schema.MEASURED_PEPTIDOME)
