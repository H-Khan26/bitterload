"""Measured peptidomes: a MaxQuant peptide table turned into one row per peptide per sample.

A measured peptidome is not a simulated one. Mass spectrometry gives a relative abundance that
depends on how a peptide ionises, so these rows carry an intensity and its share of the sample
(schema.MEASURED_PEPTIDOME), never µmol per gram. Gate 3 compares shape, not concentration:
abundance-weighted length distributions and terminal residue frequencies.

It is also not the whole hydrolysate. Each sample is the freeze-dried supernatant left after
centrifugation, 8.8 to 39.9% of the substrate mass depending on protease and dose (yield_percent
per sample), so everything here describes the soluble fraction; the residual protein that stays
in the pellet, and the free amino acids and very short peptides that the search cannot see, are
outside it while still counting towards the reported DH.

Rules applied when the table is built, each visible in the output:
  reverse hits        rows with Reverse = "+" are dropped (decoys, not peptides)
  contaminants        rows with Potential contaminant = "+" are dropped
  several proteins    the MaxQuant leading razor protein fixes the coordinates and the flanking
                      residues; the row is kept once and protein_count records how many proteins
                      the peptide maps to, so an analysis can require protein_count == 1
  zero intensity      a peptide not quantified in a sample has no row for that sample; a sample's
                      intensity shares therefore sum to one over the peptides it quantified
  match between runs  identification_type says whether the sample's own run identified the
                      peptide ("by MS/MS") or the intensity was transferred from another run
                      ("by matching"). Every row is kept, because the paper's own per-sample
                      counts include matched rows, and every count-based statistic in the
                      summary is reported for all rows and for MS/MS rows alone
  protein termini     a terminus that is the protein's own N- or C-terminus is no enzyme cut:
                      the outer residue is empty and n_term_is_protein_terminus or
                      c_term_is_protein_terminus is true
  processing sites    an end at a mature terminus is no enzyme cut either; it is flagged the same
                      way from the substrate's UniProt features, and only for proteins the
                      substrate config names (see processing_sites)
  unknown residues    a flanking residue outside the twenty canonical codes (MaxQuant writes X)
                      is kept as reported and dropped from residue statistics

Cut statistics come in two forms. An end-based share counts peptide ends, and several peptides
share one end, so ends are not independent observations of a cut: about 1.9 ends per distinct
site here. A site-based share counts distinct (protein, position) sites once, with the summed
intensity of the peptides that end there. The summary reports both.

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
IDENTIFICATION_PREFIX = "Identification type "
IDENTIFICATION_TYPES = {"By MS/MS": "by MS/MS", "By matching": "by matching"}
MSMS = "by MS/MS"
CANONICAL = frozenset(chem.AMINO_ACIDS)
CARBAMIDOMETHYL_DA = 57.021464  # fixed cysteine modification in the search
MASS_TOLERANCE_DA = 1e-3  # reported and computed masses differ in the fourth decimal
# Which rows a statistic is computed over: every quantified row, or only the ones the sample's
# own run identified. Which proteins: every leading protein, or only those the substrate names,
# the only ones whose processing sites are known.
ROW_SCOPES = ("all rows", "MS/MS rows")
PROTEIN_SCOPES = ("all proteins", "substrate proteins")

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
    yield_percent: float  # freeze-dried supernatant as a share of substrate mass


@dataclass(frozen=True)
class ProcessingSites:
    """Positions where a protein was already cut before any hydrolysis enzyme acted.

    starts holds peptide start positions that are a mature N-terminus (the residue after a signal
    peptide, a propeptide or an initiator methionine); ends holds peptide end positions that are a
    mature C-terminus. Both are keyed by accession and come from the UniProt features the
    substrate is built from, so they exist only for the proteins the substrate config names.
    """

    starts: dict[str, frozenset[int]]
    ends: dict[str, frozenset[int]]

    @property
    def accessions(self) -> frozenset[str]:
        return frozenset(self.starts) | frozenset(self.ends)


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


def processing_sites(substrate_name: str) -> ProcessingSites:
    """Mature termini of a substrate's proteins, as peptide start and end positions.

    A chain's first residue is a mature N-terminus and its last a mature C-terminus; an entry
    whose initiator methionine is removed adds position 2 as a mature N-terminus. Positions are
    1-based in the precursor, the frame MaxQuant reports peptide positions in.
    """
    starts: dict[str, set[int]] = {}
    ends: dict[str, set[int]] = {}
    for chain in substrate.build(substrate_name):
        starts.setdefault(chain.accession, set()).add(chain.start)
        ends.setdefault(chain.accession, set()).add(chain.end)
    for accession in list(starts):
        entry = substrate.fetch_entry(accession)
        if any(f["type"] == "Initiator methionine" for f in entry.get("features", [])):
            starts[accession].add(2)
    return ProcessingSites(
        starts={a: frozenset(p) for a, p in starts.items()},
        ends={a: frozenset(p) for a, p in ends.items()},
    )


def read_maxquant(path: Path, sample_names: list[str]) -> pd.DataFrame:
    """The MaxQuant peptide table with only the columns that are used, reverse hits dropped."""
    columns = [
        *RAW_COLUMNS,
        *(INTENSITY_PREFIX + name for name in sample_names),
        *(IDENTIFICATION_PREFIX + name for name in sample_names),
    ]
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

    sites = processing_sites(config["substrate"]) if config.get("substrate") else None
    base["leading_protein_in_substrate"] = (
        base["leading_protein"].isin(sites.accessions) if sites else False
    )
    for column, table in (("n_term", "starts"), ("c_term", "ends")):
        position = base["start"] if column == "n_term" else base["end"]
        flag = pd.Series(False, index=base.index)
        for accession, positions in (getattr(sites, table) if sites else {}).items():
            flag |= (base["leading_protein"] == accession) & position.isin(positions)
        base[f"{column}_is_processing_site"] = flag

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
        rows["yield_percent"] = entry.yield_percent
        identification = kept[IDENTIFICATION_PREFIX + entry.sample][present]
        rows["identification_type"] = identification.map(IDENTIFICATION_TYPES)
        if rows["identification_type"].isna().any():
            raise ValueError(f"{name}/{entry.sample}: quantified rows without an identification")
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


def scoped(frame: pd.DataFrame, row_scope: str, protein_scope: str) -> pd.DataFrame:
    """The rows a statistic covers: all or MS/MS only, all proteins or substrate proteins only."""
    if row_scope not in ROW_SCOPES or protein_scope not in PROTEIN_SCOPES:
        raise ValueError(f"unknown scope {row_scope!r}, {protein_scope!r}")
    if row_scope == "MS/MS rows":
        frame = frame[frame["identification_type"] == MSMS]
    if protein_scope == "substrate proteins":
        frame = frame[frame["leading_protein_in_substrate"]]
    return frame


def enzyme_cuts(frame: pd.DataFrame, terminus: str) -> pd.DataFrame:
    """Peptide ends at one terminus that an enzyme could have made, with site and residues.

    Protein termini and mature termini are dropped: neither was cut during hydrolysis. The site
    is the bond the end sits at, as "<leading protein>:<position>"; residues at a site are fixed
    by the protein sequence, so several peptide ends at one site agree on all of them.
    """
    side = frame[
        ~frame[f"{terminus}_is_protein_terminus"] & ~frame[f"{terminus}_is_processing_site"]
    ]
    residues = _rule_residues(side, terminus)
    position = side["start"] - 1 if terminus == "n_term" else side["end"]
    return pd.DataFrame(
        {
            "sample": side["sample"],
            "enzyme": side["enzyme"],
            "intensity_share": side["intensity_share"],
            "site": side["leading_protein"] + ":" + position.astype(str),
            **{f"res_{key}": value for key, value in residues.items()},
        }
    )


def cut_sites(cuts: pd.DataFrame) -> pd.DataFrame:
    """One row per distinct cut site per sample: the summed intensity of the ends that share it."""
    residue_columns = [column for column in cuts.columns if column.startswith("res_")]
    aggregations = {
        "enzyme": ("enzyme", "first"),
        "intensity_share": ("intensity_share", "sum"),
        "ends": ("site", "size"),
        **{column: (column, "first") for column in residue_columns},
    }
    return cuts.groupby(["sample", "site"], as_index=False, sort=True).agg(**aggregations)


def sample_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Per sample and row scope: size, intensity concentration, lengths, and what is not a cut."""
    rows = []
    for row_scope in ROW_SCOPES:
        rows.extend(_sample_rows(scoped(frame, row_scope, "all proteins"), row_scope))
    return pd.DataFrame(rows)


def _sample_rows(frame: pd.DataFrame, row_scope: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for (sample,), group in frame.groupby(["sample"], sort=False):
        weight = group["intensity_share"]
        length = group["length"]
        ordered = weight.sort_values(ascending=False)
        ends = {terminus: enzyme_cuts(group, terminus) for terminus in ("n_term", "c_term")}
        rows.append(
            {
                "rows": row_scope,
                "sample": sample,
                "enzyme": group["enzyme"].iloc[0],
                "dose_percent": group["dose_percent"].iloc[0],
                "dh_percent": group["dh_percent"].iloc[0],
                "yield_percent": group["yield_percent"].iloc[0],
                "peptides": len(group),
                "intensity_share_of_sample": float(weight.sum()),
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
                "n_term_processing_site_share": float(group["n_term_is_processing_site"].mean()),
                "c_term_processing_site_share": float(group["c_term_is_processing_site"].mean()),
                "n_term_processing_site_intensity_share": float(
                    weight[group["n_term_is_processing_site"]].sum()
                ),
                "c_term_processing_site_intensity_share": float(
                    weight[group["c_term_is_processing_site"]].sum()
                ),
                "substrate_protein_share": float(group["leading_protein_in_substrate"].mean()),
                "substrate_protein_intensity_share": float(
                    weight[group["leading_protein_in_substrate"]].sum()
                ),
                "n_term_enzyme_cut_ends": len(ends["n_term"]),
                "c_term_enzyme_cut_ends": len(ends["c_term"]),
                "n_term_enzyme_cut_sites": int(ends["n_term"]["site"].nunique()),
                "c_term_enzyme_cut_sites": int(ends["c_term"]["site"].nunique()),
            }
        )
    return rows


def length_distribution(frame: pd.DataFrame) -> pd.DataFrame:
    """Per scope, sample and length: the unweighted and intensity-weighted share."""
    rows = []
    for row_scope in ROW_SCOPES:
        for protein_scope in PROTEIN_SCOPES:
            subset = scoped(frame, row_scope, protein_scope)
            grouped = subset.groupby(["sample", "length"], sort=True)
            table = grouped.agg(
                peptides=("peptide", "size"), intensity_share=("intensity_share", "sum")
            ).reset_index()
            table["count_share"] = table["peptides"] / table.groupby("sample")[
                "peptides"
            ].transform("sum")
            # Within a scope the shares are renormalised over the rows the scope keeps.
            table["intensity_share"] /= table.groupby("sample")["intensity_share"].transform("sum")
            table.insert(0, "rows", row_scope)
            table.insert(1, "proteins", protein_scope)
            rows.append(table)
    return pd.concat(rows, ignore_index=True)


def _residue_shares(table: pd.DataFrame, column: str, prefix: str) -> pd.DataFrame:
    """Per sample and residue: how many rows of `table` carry it, by count and by intensity."""
    rows = table[table[column].isin(CANONICAL)]
    counts = rows.groupby(["sample", column], sort=True).agg(
        n=(column, "size"), weight=("intensity_share", "sum")
    )
    totals = counts.groupby("sample").transform("sum")
    shares = pd.DataFrame(
        {
            prefix: counts["n"],
            f"{prefix}_count_share": counts["n"] / totals["n"],
            f"{prefix}_intensity_share": counts["weight"] / totals["weight"],
        }
    )
    shares.index = shares.index.set_names(["sample", "residue"])
    return shares


def terminal_residues(frame: pd.DataFrame) -> pd.DataFrame:
    """Residue frequencies at each terminus, by peptide end and by distinct cut site.

    One row per scope, sample, terminus, position (P1 or P1') and residue. Ends that are protein
    termini or mature termini are left out, as are non-canonical residues: none of them is an
    enzyme cut this project can score. The site columns count each (protein, position) once, with
    the intensity of every peptide ending there, so one heavily sampled site cannot stand in for
    many cuts.
    """
    rows = []
    for row_scope in ROW_SCOPES:
        for protein_scope in PROTEIN_SCOPES:
            subset = scoped(frame, row_scope, protein_scope)
            for terminus in ("n_term", "c_term"):
                cuts = enzyme_cuts(subset, terminus)
                sites = cut_sites(cuts)
                for position in ("p1", "p1_prime"):
                    column = f"res_{position}"
                    by_end = _residue_shares(cuts, column, "ends")
                    by_site = _residue_shares(sites, column, "sites")
                    joined = by_end.join(by_site, how="outer").fillna(0.0).reset_index()
                    joined.insert(0, "rows", row_scope)
                    joined.insert(1, "proteins", protein_scope)
                    joined.insert(4, "terminus", terminus)
                    joined.insert(5, "position", position)
                    rows.append(joined)
    table = pd.concat(rows, ignore_index=True)
    for column in ("ends", "sites"):
        table[column] = table[column].astype(int)
    return table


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


def _rule_match(table: pd.DataFrame, rule: dict[str, str]) -> pd.Series:
    """Whether each row of a cut or site table satisfies every rule key it can show."""
    match = pd.Series(True, index=table.index)
    for key in ("p1", "p2", "p1_prime"):
        if key in rule:
            values = table[f"res_{key}"]
            match &= (values == "") | values.isin(set(rule[key]))
    for key in ("block_p1_prime", "block_p2_prime"):
        if key in rule:
            values = table[f"res_{key.removeprefix('block_')}"]
            match &= (values == "") | ~values.isin(set(rule[key]))
    return match


def _match_shares(table: pd.DataFrame, rule: dict[str, str], prefix: str) -> pd.DataFrame:
    """Per sample: the share of a cut or site table following the rule, by count and intensity."""
    match = _rule_match(table, rule)
    weight = table["intensity_share"]
    parts = pd.DataFrame(
        {
            "sample": table["sample"],
            "match": match,
            "weight": weight,
            "matched_weight": weight.where(match, 0.0),
        }
    ).groupby("sample", sort=True)
    totals = parts.agg(
        n=("match", "size"),
        match_share=("match", "mean"),
        weight=("weight", "sum"),
        matched=("matched_weight", "sum"),
    )
    return pd.DataFrame(
        {
            prefix: totals["n"],
            f"{prefix}_match_share": totals["match_share"],
            f"{prefix}_match_intensity_share": totals["matched"] / totals["weight"],
        }
    )


def specificity(frame: pd.DataFrame, preparations: dict[str, enzymes.Preparation]) -> pd.DataFrame:
    """How far each sample's observed cuts follow the starting rule of its own preparation.

    One row per scope, sample, endopeptidase component and terminus. A cut counts as following
    the rule when every rule key it can show holds; keys it cannot show (P2 at an N-terminal cut,
    P2' at a C-terminal cut) are treated as satisfied, and `keys_unknown` names them, so a share
    is an upper bound whenever that column is not empty. Protein termini and mature termini are
    left out, since the hydrolysis enzyme did not make them. The `ends` columns count peptide
    ends, the `sites` columns distinct (protein, position) sites; ends overcount a site that many
    peptides share, so the site columns are the defensible denominator.
    """
    rows = []
    for row_scope in ROW_SCOPES:
        for protein_scope in PROTEIN_SCOPES:
            subset = scoped(frame, row_scope, protein_scope)
            for terminus in ("n_term", "c_term"):
                cuts = enzyme_cuts(subset, terminus)
                sites = cut_sites(cuts)
                enzyme_of = cuts.groupby("sample")["enzyme"].first()
                for enzyme_key in sorted(set(enzyme_of)):
                    preparation = preparations[enzyme_key]
                    own_cuts = cuts[cuts["enzyme"] == enzyme_key]
                    own_sites = sites[sites["enzyme"] == enzyme_key]
                    for component in preparation.components:
                        if component.is_exo:
                            continue
                        unknown = sorted(
                            key
                            for key in component.rule
                            if (own_cuts[f"res_{key.removeprefix('block_')}"] == "").all()
                        )
                        samples_of = enzyme_of[enzyme_of == enzyme_key].index
                        by_end = _match_shares(own_cuts, component.rule, "ends")
                        by_site = _match_shares(own_sites, component.rule, "sites")
                        joined = by_end.join(by_site, how="outer").reindex(samples_of)
                        joined = joined.reset_index()
                        joined.insert(0, "rows", row_scope)
                        joined.insert(1, "proteins", protein_scope)
                        joined.insert(3, "enzyme", enzyme_key)
                        joined.insert(4, "component", component.name)
                        joined.insert(
                            5,
                            "rule",
                            ", ".join(f"{k}={v}" for k, v in sorted(component.rule.items())),
                        )
                        joined.insert(6, "terminus", terminus)
                        joined["keys_unknown"] = ", ".join(unknown)
                        rows.append(joined)
    return pd.concat(rows, ignore_index=True)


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


def not_enzyme_cuts(frame: pd.DataFrame) -> pd.DataFrame:
    """Per sample and terminus: the peptide ends that no hydrolysis enzyme made.

    Protein termini and mature termini (after a signal peptide, a propeptide or an initiator
    methionine) are counted in rows and in intensity, for all proteins and for the substrate's
    proteins alone. Processing sites outside the substrate config are unknowable, so the
    all-protein rows understate them; the substrate rows are the complete count. The two reasons
    overlap, so not_enzyme_cut_rows is their union, and what is left is the enzyme-cut ends and
    the distinct sites those ends sit on.
    """
    rows = []
    for protein_scope in PROTEIN_SCOPES:
        subset = scoped(frame, "all rows", protein_scope)
        for terminus in ("n_term", "c_term"):
            for sample, group in subset.groupby("sample", sort=True):
                weight = group["intensity_share"] / group["intensity_share"].sum()
                protein_end = group[f"{terminus}_is_protein_terminus"]
                processed = group[f"{terminus}_is_processing_site"]
                # The two overlap wherever a mature terminus is also the precursor's own end,
                # which is most C-termini, so the union is reported rather than a sum.
                neither = protein_end | processed
                cuts = enzyme_cuts(group, terminus)
                rows.append(
                    {
                        "proteins": protein_scope,
                        "sample": sample,
                        "enzyme": group["enzyme"].iloc[0],
                        "terminus": terminus,
                        "rows_in_scope": len(group),
                        "protein_terminus_rows": int(protein_end.sum()),
                        "protein_terminus_intensity_share": float(weight[protein_end].sum()),
                        "processing_site_rows": int(processed.sum()),
                        "processing_site_intensity_share": float(weight[processed].sum()),
                        "not_enzyme_cut_rows": int(neither.sum()),
                        "not_enzyme_cut_intensity_share": float(weight[neither].sum()),
                        "enzyme_cut_ends": len(cuts),
                        "enzyme_cut_sites": int(cuts["site"].nunique()),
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
        "not_enzyme_cuts": not_enzyme_cuts(frame),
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
