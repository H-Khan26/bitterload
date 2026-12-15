"""Offline validation of everything committed: configs, curated tables and their cross-references.

Run by `bitterload check` and in CI. It needs no network and no fetched data.
"""

from __future__ import annotations

import tomllib

import pandas as pd

from bitterload import (
    chem,
    corpus,
    enzymes,
    features,
    labels,
    objective,
    parameters,
    paths,
    peptidome,
    prereg,
    registry,
    rungs,
    schema,
    specificity,
    splits,
    substrate,
    thesis,
)


def _datasets() -> list[str]:
    found = []
    for dataset in registry.load_manifest().values():
        if dataset.access == "open" and not dataset.files:
            found.append(f"datasets.{dataset.name}: open dataset without files")
        for data_file in dataset.files:
            if dataset.access == "open" and not data_file.url:
                found.append(f"datasets.{dataset.name}/{data_file.name}: no url")
            if dataset.access == "open" and not data_file.sha256 and not dataset.pinned_by:
                found.append(
                    f"datasets.{dataset.name}/{data_file.name}: no sha256 and no pinned_by"
                )
            if dataset.access == "curated" and not dataset.path(data_file.name).exists():
                found.append(f"datasets.{dataset.name}/{data_file.name}: curated file missing")
    return found


def _substrates() -> list[str]:
    found = []
    for path in sorted(substrate.CONFIG_DIR.glob("*.toml")):
        config = tomllib.loads(path.read_text())
        accessions = [p["accession"] for p in config["proteins"]]
        if len(set(accessions)) != len(accessions):
            found.append(f"substrates.{path.stem}: duplicate accession")
        for protein in config["proteins"]:
            if len(protein.get("sequence_md5", "")) != 32:
                found.append(f"substrates.{path.stem}.{protein['accession']}: no sequence_md5 pin")
        shared = [p for p in config["proteins"] if "mass_share" in p]
        if shared and len(shared) != len(config["proteins"]):
            found.append(f"substrates.{path.stem}: mass_share is given for some proteins only")
        if shared:
            total = sum(float(p["mass_share"]) for p in shared)
            if abs(total - 1.0) > 1e-3:
                found.append(f"substrates.{path.stem}: mass shares sum to {total:.4f}, not 1")
            if any(float(p["mass_share"]) <= 0 for p in shared):
                found.append(f"substrates.{path.stem}: a mass share is not positive")
            # A single-protein substrate needs no source: its share is one by construction.
            if len(shared) > 1 and "mass_share_source" not in config:
                found.append(f"substrates.{path.stem}: mass shares without mass_share_source")
    return found


def _peptidomes() -> list[str]:
    """Peptidome configs: a known substrate and enzyme per sample, and one row per sample name."""
    found = []
    preparations = enzymes.load()
    for path in sorted(peptidome.CONFIG_DIR.glob("*.toml")):
        config = tomllib.loads(path.read_text())
        where = f"peptidomes.{path.stem}"
        if config["raw_dataset"] not in registry.load_manifest():
            found.append(f"{where}: raw_dataset '{config['raw_dataset']}' is not registered")
        if (
            config.get("substrate")
            and not (substrate.CONFIG_DIR / f"{config['substrate']}.toml").exists()
        ):
            found.append(f"{where}: substrate '{config['substrate']}' has no config")
        try:
            samples = peptidome.samples(config)
        except TypeError as error:
            found.append(f"{where}: sample entries do not match the Sample fields ({error})")
            continue
        names = [sample.sample for sample in samples]
        if len(set(names)) != len(names):
            found.append(f"{where}: duplicate sample name")
        for sample in samples:
            if sample.enzyme not in preparations:
                found.append(f"{where}.{sample.sample}: unknown enzyme '{sample.enzyme}'")
            if not 0.0 < sample.dh_percent <= 100.0:
                found.append(f"{where}.{sample.sample}: DH {sample.dh_percent} is outside (0, 100]")
        limits = peptidome.detectable(config)
        if not 0 < limits.min_length <= limits.max_length:
            found.append(f"{where}: detectable length range is not ordered")
        if not 0.0 < limits.min_mass_da <= limits.max_mass_da:
            found.append(f"{where}: detectable mass range is not ordered")
    return found


def _corpus() -> list[str]:
    studies = pd.read_csv(corpus.DIRECTORY / "studies.csv", comment="#")
    treatments = pd.read_csv(corpus.DIRECTORY / "treatments.csv", comment="#")
    outcomes = pd.read_csv(corpus.DIRECTORY / "outcomes.csv", comment="#")
    found = (
        schema.problems(studies, schema.STUDIES)
        + schema.problems(treatments, schema.TREATMENTS)
        + schema.problems(outcomes, schema.OUTCOMES)
    )
    if found:
        return found
    if not set(treatments["study_id"]) <= set(studies["study_id"]):
        found.append("corpus: treatments reference an unknown study")
    if not set(outcomes["treatment_id"]) <= set(treatments["treatment_id"]):
        found.append("corpus: outcomes reference an unknown treatment")

    # Studies the pipeline will simulate must name only preparations that have a definition.
    preparations = enzymes.load()
    simulated = studies.loc[studies["role"].isin(["development", "confirmatory"]), "study_id"]
    rows = treatments[treatments["study_id"].isin(simulated)]
    for name in sorted(set(rows["enzyme_preparation"]) - {"none"}):
        if enzymes.resolve(name, preparations) is None:
            found.append(f"corpus: no enzyme definition matches '{name}'")
    return found


def _analysis_plan() -> list[str]:
    plan = tomllib.loads(prereg.ANALYSIS_PLAN.read_text())
    found = []
    named = [
        plan["objective"]["primary_aggregation"],
        *plan["objective"]["sensitivity_aggregations"],
    ]
    for name in named:
        if name not in objective.AGGREGATIONS:
            found.append(f"analysis_plan: unknown aggregation '{name}'")
    if plan["objective"]["primary_aggregation"] != objective.PRIMARY:
        found.append("analysis_plan: primary aggregation differs from objective.PRIMARY")
    studies = set(pd.read_csv(corpus.DIRECTORY / "studies.csv", comment="#")["study_id"])
    for study in plan["corpus"]["development_studies"]:
        if study not in studies:
            found.append(f"analysis_plan: development study '{study}' is not in the corpus")
    if prereg.state() == "broken":
        found.append("prereg: a locked file has changed since predictions were locked")
    return found


def _skeleton() -> list[str]:
    config = tomllib.loads((paths.CONFIGS / "skeleton.toml").read_text())
    studies = pd.read_csv(corpus.DIRECTORY / "studies.csv", comment="#").set_index("study_id")
    found = [
        f"skeleton.substrates: '{name}' has no substrate config"
        for name in config["substrates"].values()
        if not (substrate.CONFIG_DIR / f"{name}.toml").exists()
    ]
    for table in ("h_tot", "tasting"):
        found += [
            f"skeleton.{table}: unknown study '{study}'"
            for study in config[table]
            if study not in studies.index
        ]
    preset = config.get("engine", {}).get("preset")
    if preset not in parameters.presets():
        found.append(f"skeleton.engine.preset: '{preset}' is not in configs/engine.toml")
    scored = config["scored_study"]
    if scored not in studies.index or studies.loc[scored, "role"] != "development":
        found.append(f"skeleton.scored_study: '{scored}' is not a development study")
    return found


def _theses() -> list[str]:
    found = []
    datasets = registry.load_manifest()
    for name in thesis.DATASETS:
        registered = {f.name for f in datasets[name].files}
        missing = sorted({f"{t}.csv" for t in thesis.TABLES} - registered)
        if missing:
            found.append(f"datasets.{name}: files {missing} not registered")
        else:
            found += thesis.problems(name)
    return found


def _engine() -> list[str]:
    """Every preset loads, names only known preparations and matrices, and states statuses."""
    found = []
    preparations = enzymes.load()
    for name, raw in tomllib.loads(parameters.MATRICES.read_text()).items():
        if raw.get("status") not in specificity.STATUSES:
            found.append(f"merops_matrices.{name}: status must be one of {specificity.STATUSES}")
        found += specificity.table_problems(f"merops_matrices.{name}", raw.get("factors", {}))
    for name in parameters.presets():
        try:
            params = parameters.preset(name)
        except ValueError as error:
            found.append(f"engine.{name}: {error}")
            continue
        found += parameters.problems(params, preparations)
        for key in params.models:
            known = {f"{p.key}/{c.name}" for p in preparations.values() for c in p.components}
            ids = {c.merops_id for p in preparations.values() for c in p.components}
            if key not in known | ids:
                found.append(f"engine.{name}.models: '{key}' names no component")
    return found


CHEESE_GROUP_SIZES = {"I": 38, "II": 70, "III": 26, "IV": 75, "V": 26}  # as the compilation states


def _threshold_tables() -> list[str]:
    """The committed threshold tables: shape, units and sequences, without any fetched data."""
    found = []
    cheese = pd.read_csv(paths.CURATED / "kuhfeld2023" / "thresholds.csv", comment="#").fillna("")
    sizes = cheese.groupby("group").size().to_dict()
    if sizes != CHEESE_GROUP_SIZES:
        found.append(f"kuhfeld2023: group sizes {sizes} are not {CHEESE_GROUP_SIZES}")
    for row in cheese.itertuples():
        sequence = str(row.sequence)
        if not chem.is_canonical(sequence):
            if labels.exclusion_reason(sequence) == "":
                found.append(f"kuhfeld2023: {sequence} is neither canonical nor excludable")
            continue
        # Table 2.6 prints VYP with LPPL's length and weight; that one row is known.
        printed = int(str(row.length_aa)) if row.length_aa else len(sequence)
        if printed != len(sequence) and sequence != "VYP":
            found.append(
                f"kuhfeld2023: {sequence} has {len(sequence)} residues, table says {printed}"
            )

    xu_chung = pd.read_csv(paths.CURATED / "xu-chung2019" / "thresholds.csv", comment="#")
    stated = 1000.0 * 10.0 ** -xu_chung["log_inv_T_M"]
    if not ((stated - xu_chung["threshold_mM"]).abs() < 1e-3).all():
        found.append("xu-chung2019: threshold_mM does not follow from log_inv_T_M")

    rohrl = pd.read_csv(paths.CURATED / "rohrl2026" / "thresholds.csv", comment="#")
    for name, frame, column in (
        ("xu-chung2019", xu_chung, "seq"),
        ("rohrl2026", rohrl, "sequence"),
    ):
        bad = sorted({s for s in frame[column] if not chem.is_canonical(str(s))})
        if bad:
            found.append(f"{name}: non-canonical sequences {bad[:5]}")

    # Every citation the label table resolves must give a DOI-shaped or clearly marked id.
    for citation, identifier in labels.DOI_BY_CITATION.items():
        if labels.reference_key(citation.title()) == "" and not citation[0].isalpha():
            found.append(f"labels: citation key '{citation}' does not parse")
        if not (
            identifier.startswith("10.")
            or identifier.startswith(("mediatum", "rnd.", "in-house", "patent"))
        ):
            found.append(f"labels: reference id '{identifier}' is not a DOI or a marked stand-in")
    shaped = [
        reference
        for reference in labels.LAB_BY_REFERENCE
        if not (
            reference.startswith("10.")
            or reference.startswith(("mediatum", "rnd.", "in-house", "patent"))
        )
    ]
    if shaped:
        found.append(f"labels: laboratory keys that are not reference ids: {shaped[:3]}")
    both = sorted(set(labels.COMPILATIONS) & {"10.1021/jm00393a031"})
    if both and labels.laboratory("10.1021/jm00393a031") != "fujita":
        found.append("labels: the QSAR compilation lost its laboratory")
    return found


def _splits() -> list[str]:
    """Split invariants on the committed curated peptides: one fold each, components closed."""
    peptides = sorted(
        {
            str(s)
            for s in pd.read_csv(paths.CURATED / "xu-chung2019" / "thresholds.csv", comment="#")[
                "seq"
            ]
        }
        | {
            str(s)
            for s in pd.read_csv(paths.CURATED / "rohrl2026" / "thresholds.csv", comment="#")[
                "sequence"
            ]
        }
    )
    found = []
    components = splits.kmer_components(peptides)
    if set(components) != set(peptides):
        found.append(
            "splits: kmer_components does not place every peptide in exactly one component"
        )
    owners: dict[str, str] = {}
    for peptide in peptides:
        for start in range(len(peptide) - splits.KMER + 1):
            stretch = peptide[start : start + splits.KMER]
            other = owners.setdefault(stretch, components[peptide])
            if other != components[peptide]:
                found.append(
                    f"splits: '{stretch}' spans two components ({other}, {components[peptide]})"
                )
    clusters = splits.identity_clusters(peptides)
    if set(clusters) != set(peptides):
        found.append(
            "splits: identity_clusters does not place every peptide in exactly one cluster"
        )
    for peptide, representative in clusters.items():
        if (
            peptide != representative
            and splits._identity(peptide, representative) < splits.IDENTITY
        ):
            found.append(f"splits: {peptide} sits in {representative} below the identity threshold")

    # The k-mer design is exactly the grouping the leakage flag tests, so it must flag nothing.
    frame = pd.DataFrame({"peptide": peptides, "kmer": [components[p] for p in peptides]})
    if bool(splits.leakage(frame, "kmer").any()):
        found.append("splits: the k-mer design leaks a 4-mer across its own components")
    shared = pd.DataFrame({"peptide": peptides, "one": ["one"] * len(peptides)})
    relatives = splits.leakage(shared, "one")
    if bool(relatives.any()):
        found.append("splits: a single fold cannot leak, yet leakage() flagged a peptide")
    return found


def run_all() -> list[str]:
    found = []
    for check in (
        _datasets,
        _substrates,
        _peptidomes,
        _corpus,
        _analysis_plan,
        _skeleton,
        _theses,
        _engine,
        _threshold_tables,
        _splits,
    ):
        found.extend(check())
    found.extend(features.problems())
    found.extend(rungs.problems())
    found.extend(enzymes.problems(enzymes.load()))
    for directory in (paths.CONFIGS, paths.CURATED, paths.PREREG):
        if not directory.is_dir():
            found.append(f"missing directory {directory.relative_to(paths.ROOT)}")
    return found
