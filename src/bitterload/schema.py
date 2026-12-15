"""Column contracts for the tables that modules exchange.

Stages hand each other DataFrames; these contracts are the interface between them. A stage
validates what it reads and what it writes, so a wrong unit or a missing column fails at the
boundary instead of inside a ranking.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from bitterload import chem


@dataclass(frozen=True)
class Column:
    name: str
    kind: str  # str | float | int | bool
    nullable: bool = False
    allowed: tuple[str, ...] = ()
    peptide: bool = False  # values must be canonical amino-acid sequences


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    key: tuple[str, ...] = ()


# One record per published measurement of a peptide; pooling and de-duplication happen later.
LABELS = Table(
    "labels",
    (
        Column("peptide", "str", peptide=True),
        Column("bitter", "bool"),
        # Human bitter threshold, log10 of mol/L. Empty when only the class is known.
        Column("log10_threshold_m", "float", nullable=True),
        # Non-bitter peptides are right-censored: not bitter up to this log10 mol/L.
        Column("tested_up_to_log10_m", "float", nullable=True),
        Column("source", "str"),  # dataset name in configs/datasets.toml
        Column("reference", "str", nullable=True),  # DOI of the original measurement
        Column(
            "food_source",
            "str",
            allowed=("dairy", "legume", "potato", "cereal", "other", "unspecified"),
        ),
        # A: CC BY transcription. B: open repository copy. C: non-commercial, never released.
        Column("licence_tier", "str", allowed=("A", "B", "C")),
    ),
)

# One row per peptide per digestion condition, averaged over replicate digests. A peptide of one
# residue is a free amino acid (released by an exopeptidase or between two adjacent endo sites).
PEPTIDOME = Table(
    "peptidome",
    (
        Column("substrate", "str"),
        Column("enzyme", "str"),
        Column("dh_percent", "float"),
        Column("peptide", "str", peptide=True),
        Column("umol_per_g_protein", "float"),
        # simulated | measured | native (present in the isolate before hydrolysis)
        Column("origin", "str", allowed=("simulated", "measured", "native")),
    ),
    key=("substrate", "enzyme", "dh_percent", "peptide", "origin"),
)

# One row per peptide per measured sample. Mass spectrometry gives relative abundance, so this
# table carries intensity and its share of the sample, never umol_per_g_protein.
MEASURED_PEPTIDOME = Table(
    "measured_peptidome",
    (
        Column("dataset", "str"),
        Column("sample", "str"),
        Column("enzyme", "str"),
        Column("dose_percent", "float"),
        Column("dh_percent", "float"),
        # Freeze-dried supernatant as a share of substrate mass: these peptides are the soluble
        # fraction of the hydrolysate, not all of it.
        Column("yield_percent", "float"),
        Column("peptide", "str", peptide=True),
        Column("length", "int"),
        Column("mass_da", "float"),  # monoisotopic, carbamidomethyl C, as MaxQuant reports
        # Match between runs is on: a quantified peptide may have been identified in another run.
        Column("identification_type", "str", allowed=("by MS/MS", "by matching")),
        Column("leading_protein", "str"),  # MaxQuant leading razor protein
        Column("protein_count", "int"),  # proteins the peptide maps to
        Column("leading_protein_in_substrate", "bool"),
        Column("start", "int"),  # 1-based position in the leading protein's precursor
        Column("end", "int"),
        # The residues around each cut. At a protein terminus the outer residue does not exist:
        # it is empty and the terminus is flagged instead.
        Column("n_term_p1", "str", nullable=True),  # residue before the peptide
        Column("n_term_p1_prime", "str"),  # first residue of the peptide
        Column("c_term_p1", "str"),  # last residue of the peptide
        Column("c_term_p1_prime", "str", nullable=True),  # residue after the peptide
        Column("n_term_is_protein_terminus", "bool"),
        Column("c_term_is_protein_terminus", "bool"),
        # An end at a mature terminus (after a signal peptide or propeptide, or after an initiator
        # methionine) came from processing, not from the hydrolysis enzyme. Only knowable for
        # proteins in the substrate config: false elsewhere, which does not mean "enzyme cut".
        Column("n_term_is_processing_site", "bool"),
        Column("c_term_is_processing_site", "bool"),
        Column("intensity", "float"),
        Column("intensity_share", "float"),  # of the sample's total intensity
    ),
    key=("dataset", "sample", "peptide"),
)

# One row per chain per digestion condition: how reachable the DH was by specific cleavage.
DIGEST_DIAGNOSTICS = Table(
    "digest_diagnostics",
    (
        Column("substrate", "str"),
        Column("enzyme", "str"),
        Column("dh_percent", "float"),
        Column("chain_id", "str"),
        Column("accession", "str"),
        Column("protein_class", "str"),
        # cut: p <= 1 | saturated: p > 1, simulated at 1 (engine.py: some stage past its
        # capacity) | native: free peptide, not digested | complete: every site cut whatever
        # the DH (complete=True)
        Column("status", "str", allowed=("cut", "saturated", "native", "complete")),
        Column("umol_per_g_protein", "float"),  # the chain's abundance in the substrate
        Column("bonds", "int"),
        Column("sites", "int"),
        Column("bond_fraction_target", "float"),
        # Endo cuts needed per endo site: site_probability of the endo share of the target, over
        # the molecules some endo stage attacks; inf when the chain has no site.
        Column("p_raw", "float"),
        Column("p_used", "float"),  # mean expected endo cuts per endo site
        Column("bond_fraction_expected", "float"),  # expected endo + exo cuts per bond
        Column("bond_fraction_reached", "float"),  # cuts per bond in the peptidome produced
        Column("ignored_components", "str", nullable=True),  # components no stage uses
    ),
    key=("substrate", "enzyme", "dh_percent", "chain_id"),
)

# One row per digestion stage per chain (engine.py): exposure solved and how reachable the
# stage's share of the DH was. Native chains have no rows.
STAGE_DIAGNOSTICS = Table(
    "stage_diagnostics",
    (
        Column("substrate", "str"),
        Column("enzyme", "str"),
        Column("dh_percent", "float"),
        Column("stage", "int"),  # position in the plan
        Column("kind", "str", allowed=("endo", "exo")),
        Column("preparation", "str"),
        Column("components", "str"),
        Column("allocation", "str", allowed=("per-chain", "shared")),
        Column("chain_id", "str"),
        # Endo components with no site anywhere on the substrate; their share went to the others.
        Column("dropped_components", "str", nullable=True),
        Column("status", "str", allowed=("cut", "saturated", "complete")),
        Column("dh_share", "float"),
        Column("intact_fraction", "float", nullable=True),  # phi; empty for exo stages
        Column("exposure", "float"),  # t (endo) or tau (exo); inf when saturated or complete
        Column("sites", "int"),  # bonds (endo) or N-terminal positions (exo) with a nonzero rate
        Column("sites_effective", "float", nullable=True),  # Kish (sum w)^2 / sum w^2, endo
        Column("bond_fraction_target", "float"),  # the stage's share of the target
        Column("p_raw", "float"),  # target / capacity at infinite exposure; > 1 unreachable
        # target / (capacity S_eff / S): a heuristic flag for a DH only minor sites supply, not a
        # probability; above 1 the DH is still reachable unless p_raw is above 1 too.
        Column("p_raw_effective", "float", nullable=True),
        Column("bond_fraction_reached", "float"),  # new cuts in this stage per bond
    ),
    key=("substrate", "enzyme", "dh_percent", "stage", "chain_id"),
)

# The sensory corpus is three tables so that model inputs and measured outcomes stay apart.
ROLES = ("development", "confirmatory", "secondary", "excluded")

# One row per within-study group: one substrate tasted by one panel on one scale.
STUDIES = Table(
    "studies",
    (
        Column("study_id", "str"),
        Column("citation", "str"),
        Column("doi", "str"),
        Column("substrate", "str"),
        Column("n_enzymes", "int"),
        Column("sensory_tier", "str", allowed=("panel", "etongue")),
        Column("sensory_method", "str", nullable=True),
        Column("bitterness_scale", "str", nullable=True),
        Column("panel_n", "int", nullable=True),
        # OPA-TCA is OPA on a TCA supernatant: it counts free amino acids and is not a bond count.
        Column("dh_method", "str", nullable=True, allowed=("OPA", "TNBS", "pH-stat", "OPA-TCA")),
        Column("dh_method_detail", "str", nullable=True),
        Column("role", "str", allowed=ROLES),
        Column("role_reason", "str"),
        # When and against which source the group's rows were checked a second time.
        Column("second_reading", "str", nullable=True),
    ),
    key=("study_id",),
)

# One row per enzyme treatment: everything the model may see.
TREATMENTS = Table(
    "treatments",
    (
        Column("treatment_id", "str"),
        Column("study_id", "str"),
        Column("enzyme_preparation", "str"),  # "none" is the untreated reference
        Column("supplier", "str", nullable=True),
        Column("e_s", "str", nullable=True),
        Column("ph", "str", nullable=True),
        Column("temperature_c", "str", nullable=True),
        Column("time_min", "str", nullable=True),
        Column("dh_percent", "float", nullable=True),
        Column("notes", "str", nullable=True),
    ),
    key=("treatment_id",),
)

# Measured bitterness on each study's own scale; never comparable across studies.
OUTCOMES = Table(
    "outcomes",
    (
        Column("treatment_id", "str"),
        Column("bitterness", "float"),
        Column("approximate", "bool"),  # read from a figure
        Column("error", "float", nullable=True),
        Column("error_kind", "str", nullable=True, allowed=("SD", "SEM")),
        Column("value_source", "str"),
    ),
    key=("treatment_id",),
)


# Peptide release along a hydrolysis, from theses and paper supplements (data/curated/<dataset>/).
# One row per hydrolysis sampling point.
THESIS_CONDITIONS = Table(
    "thesis_conditions",
    (
        Column("sample_id", "str"),
        Column("series_id", "str"),  # one hydrolysis condition sampled along DH or time
        Column("replicate", "int"),  # independent hydrolysis run within the series
        Column("enzyme", "str"),
        Column("enzyme_source", "str"),
        Column("substrate", "str"),
        Column("substrate_detail", "str", nullable=True),
        Column("substrate_g_per_l", "float"),  # in the hydrolysis
        Column("concentration_basis", "str", allowed=("powder", "protein")),
        # Concentration of the analysed (injected) sample that the uM values refer to.
        Column("analysed_g_per_l", "float", nullable=True),
        # Molar concentration of the parent protein in the analysed sample.
        Column("injected_c0_um", "float", nullable=True),
        Column("e_s", "str"),
        Column("ph", "float"),
        Column("temperature_c", "float"),
        # Sampling point: DH by dh_method, time since enzyme addition, or both.
        Column("dh_percent", "float", nullable=True),
        Column("time_s", "float", nullable=True),
        Column("dh_method", "str"),
        Column("h_tot_mmol_per_g", "float"),
        Column("dh_detail", "str", nullable=True),
        # False when the source tabulates only part of the peptides (see the file header).
        Column("peptides_complete", "bool"),
        Column("source", "str"),  # pages of the conditions
    ),
    key=("sample_id",),
)

# One row per peptide per sampling point, as tabulated.
PEPTIDE_STATUS = ("quantified", "not_detected", "not_reported")
THESIS_PEPTIDES = Table(
    "thesis_peptides",
    (
        Column("sample_id", "str"),
        Column("protein", "str"),
        Column("accession", "str"),
        Column("variant", "str", nullable=True),  # as the thesis marks it; empty when unmarked
        Column("start", "int"),  # mature numbering, as the thesis numbers it
        Column("end", "int"),
        Column("label", "str"),  # as printed
        Column("sequence", "str", peptide=True),
        Column("concentration_um", "float", nullable=True),
        # quantified: value printed | not_detected: marked as not found | not_reported: blank cell
        Column("status", "str", allowed=PEPTIDE_STATUS),
        Column("flags", "str", nullable=True),
        Column("sequence_check", "str"),  # derived sequence against the thesis peptide list
        Column("source", "str"),
    ),
    key=("sample_id", "protein", "start", "end", "variant"),
)

# Mature sequences the peptide positions refer to.
THESIS_PROTEINS = Table(
    "thesis_proteins",
    (
        Column("protein", "str"),
        Column("accession", "str"),
        Column("variant", "str"),
        Column("default_variant", "bool"),  # used for peptides that name no variant
        Column("uniprot_sequence_version", "int"),
        Column("precursor_start", "int"),  # mature chain span in the UniProt precursor
        Column("precursor_end", "int"),
        Column("substitutions", "str", nullable=True),  # relative to the UniProt sequence
        Column("sequence", "str", peptide=True),
    ),
    key=("protein", "variant"),
)

# One row per cleavage site per series per source table: selectivity and rate constants.
THESIS_SITES = Table(
    "thesis_sites",
    (
        Column("series_id", "str"),
        Column("table", "str"),  # the thesis table the row comes from
        Column("protein", "str"),
        Column("accession", "str"),
        Column("variant", "str", nullable=True),
        Column("p1_position", "int"),  # mature residue N-terminal to the cleaved bond
        Column("p1_residue", "str"),
        Column("selectivity_percent", "float", nullable=True),
        Column("selectivity_se", "float", nullable=True),
        Column("rate_constant", "float", nullable=True),
        Column("rate_constant_se", "float", nullable=True),
        Column("rate_unit", "str", nullable=True),
        Column("category", "str", nullable=True),
        Column("source", "str"),
    ),
    key=("series_id", "table", "protein", "variant", "p1_position"),
)

# Scalar results per sample or series: intact protein, coverages, DH from peptides, fits.
THESIS_QUALITY = Table(
    "thesis_quality",
    (
        Column("scope", "str"),  # sample_id, series_id or a named group
        Column("quantity", "str"),
        Column("value", "float"),
        Column("se", "float", nullable=True),
        Column("unit", "str"),
        Column("source", "str"),
    ),
    key=("scope", "quantity"),
)


def problems(frame: pd.DataFrame, table: Table) -> list[str]:
    """Every way a frame breaks its contract; empty when it conforms."""
    found = []
    missing = [c.name for c in table.columns if c.name not in frame.columns]
    if missing:
        return [f"{table.name}: missing columns {missing}"]
    for column in table.columns:
        values = frame[column.name]
        present = values.dropna()
        if not column.nullable and len(present) != len(values):
            found.append(f"{table.name}.{column.name}: {values.isna().sum()} empty value(s)")
        if column.allowed:
            bad = sorted(set(present.astype(str)) - set(column.allowed))
            if bad:
                found.append(f"{table.name}.{column.name}: values outside {column.allowed}: {bad}")
        if column.peptide:
            bad = sorted({p for p in present.astype(str) if not chem.is_canonical(p)})
            if bad:
                found.append(f"{table.name}.{column.name}: non-canonical sequences {bad[:5]}")
        if column.kind in {"float", "int"}:
            numeric = pd.to_numeric(present, errors="coerce")
            if numeric.isna().any():
                found.append(f"{table.name}.{column.name}: non-numeric value(s)")
    if table.key and frame.duplicated(list(table.key)).any():
        found.append(f"{table.name}: duplicate rows for key {table.key}")
    return found


def validate(frame: pd.DataFrame, table: Table) -> pd.DataFrame:
    found = problems(frame, table)
    if found:
        raise ValueError("; ".join(found))
    return frame


def read_csv(path: Path, table: Table) -> pd.DataFrame:
    """Read a committed table; lines starting with # carry provenance and are skipped."""
    return validate(pd.read_csv(path, comment="#"), table)
