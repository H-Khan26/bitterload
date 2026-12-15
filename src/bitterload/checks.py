"""Offline validation of everything committed: configs, curated tables and their cross-references.

Run by `bitterload check` and in CI. It needs no network and no fetched data.
"""

from __future__ import annotations

import tomllib

import pandas as pd

from bitterload import (
    corpus,
    enzymes,
    objective,
    parameters,
    paths,
    peptidome,
    prereg,
    registry,
    schema,
    specificity,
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
    ):
        found.extend(check())
    found.extend(enzymes.problems(enzymes.load()))
    for directory in (paths.CONFIGS, paths.CURATED, paths.PREREG):
        if not directory.is_dir():
            found.append(f"missing directory {directory.relative_to(paths.ROOT)}")
    return found
