"""Gate 3 runs: every evaluation of configs/gate3.toml scored and recorded under results/.

    bitterload gate3 --stage unfitted   the phase3 preset on every evaluation (stage 1)
    bitterload gate3 --stage fitted     the fits of configs/gate3.toml, then every evaluation
                                        under the unfitted and the fitted parameters (stage 2)

Each run folder holds samples.csv (the observed side as data), evaluations.csv (one row per
evaluation and statistic: model, nulls and controls, bootstrap differences), per_sample.csv
and verdict.json (the pass rule over the primary rows). A fitted run adds fits.csv (every
fitted value against its start), fit_summary.csv (losses, free parameters, observations),
mechanism.csv (allocation and phi compared on the fit data) and intact.csv (intact protein
remaining against DH, observed and simulated).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from bitterload import (
    gate3,
    gate3fit,
    gate3report,
    parameters,
    paths,
    peptidome,
    runs,
    substrate,
    thesis,
)
from bitterload.parameters import EngineParams

EXPERIMENT = "phase3/gate3"


def _record_inputs(run: runs.Run) -> None:
    run.use_frame(f"peptidome/{gate3.POTATO}", peptidome.read(gate3.POTATO))
    for dataset in thesis.DATASETS:
        for table in thesis.TABLES:
            run.use_file(thesis.path(dataset, table))
    for name in ("gate3.toml", "engine.toml", "enzymes.toml", "merops_matrices.toml"):
        run.use_file(paths.CONFIGS / name)
    for name in ("potato", "whey", "alpha-lactalbumin", "beta-lactoglobulin", "beta-casein"):
        run.use_file(substrate.CONFIG_DIR / f"{name}.toml")
        for path in substrate.source_files(name):
            run.use_file(path)


def _write(run: runs.Run, tables: dict[str, pd.DataFrame], extra: dict[str, Any]) -> Path:
    for name, table in tables.items():
        table.to_csv(run.directory / f"{name}.csv", index=False)
    for name, value in extra.items():
        (run.directory / f"{name}.json").write_text(json.dumps(value, indent=2, default=str) + "\n")
    run.write_record()
    return run.directory


def run_unfitted(resamples: int | None = None) -> Path:
    """Stage 1: the unfitted phase3 preset on every evaluation, with nulls and controls."""
    config = gate3.load_config()
    resamples = resamples or int(config["bootstrap"]["resamples"])
    samples = gate3.all_samples()
    evaluations = gate3.expand(config["evaluations"], samples)
    run = runs.start_run(
        EXPERIMENT,
        {"stage": "unfitted", "resamples": resamples, "gate3": config},
        seed=int(config["seed"]),
    )
    _record_inputs(run)
    rows, per_sample = gate3.run_evaluations(
        evaluations,
        samples,
        gate3.unfitted_params(),
        resamples=resamples,
        seed=int(config["seed"]),
        label="unfitted",
    )
    result = gate3.verdict(rows)
    directory = _write(
        run,
        {
            "samples": gate3.sample_table(samples),
            "evaluations": rows,
            "per_sample": per_sample,
        },
        {"verdict": {"unfitted": result}},
    )
    print_summary(rows, {"unfitted": result})
    print(f"-> {directory}")
    return directory


INTACT_SERIES = {
    "blp": ("wpi1_ph7", "wpi1_ph8", "wpi1_ph9"),
    "pepsin": ("pepsin-ph1", "pepsin-ph2", "pepsin-ph3"),
}
FIT_DATA = {
    "pepsin": "vreeke2023-pepsin pH 2",
    "blp": "butre2014 1% WPI pH 8",
    "neutrase-fit-patatin": "pxd034139 Neutrase_1, Neutrase_3, patatin sites",
    "neutrase-fit-rest": "pxd034139 Neutrase_1, Neutrase_3, non-patatin sites",
    "alcalase-fit-patatin": "pxd034139 Alcalase_1, Alcalase_3, patatin sites",
    "alcalase-fit-rest": "pxd034139 Alcalase_1, Alcalase_3, non-patatin sites",
}


REFIT_DATA = {
    "pepsin": "vreeke2023-pepsin pH 1, 2 and 3",
    "blp": "butre2014 1% WPI pH 7, 8 and 9",
    "neutrase": "pxd034139 Neutrase_1, Neutrase_3, all substrate classes",
    "alcalase": "pxd034139 Alcalase_1, Alcalase_3, all substrate classes",
}


def fit_tables(
    fits: Mapping[str, gate3fit.FitResult], data: Mapping[str, str] = FIT_DATA
) -> dict[str, pd.DataFrame]:
    """Fitted values against their starts, fit losses and sizes, and the mechanism comparison."""
    values, summary, mechanism = [], [], []
    for name, fit in fits.items():
        for key, value in fit.values.items():
            start = fit.start.get(key, 0.1 if key == "share" else 1.0)
            if key == "phi":
                start = 0.0
            moved = (
                math.log2(value / start)
                if start > 0 and value > 0 and key not in ("phi", "allocation_shared")
                else value - start
            )
            values.append(
                {
                    "fit": name,
                    "parameter": key,
                    "value": value,
                    "start": start,
                    "moved": moved,
                    "moved_unit": "log2 ratio"
                    if key not in ("phi", "allocation_shared")
                    else "difference",
                    "status": "fitted",
                    "fit_data": data[name],
                }
            )
        summary.append(
            {
                "fit": name,
                "fit_data": data[name],
                "free_parameters": fit.free_parameters,
                "observed_distinct_sites": fit.observed_sites,
                "observed_site_units": fit.observed_site_units,
                "observed_peptides": fit.observed_peptides,
                **{f"loss_{k}": v for k, v in fit.loss.items()},
                "notes": " | ".join(fit.notes),
            }
        )
        mechanism += [{"fit": name, **row} for row in fit.comparison]
    return {
        "fits": pd.DataFrame(values),
        "fit_summary": pd.DataFrame(summary),
        "mechanism": pd.DataFrame(mechanism),
    }


def intact_table(
    samples: Mapping[str, gate3.Observed], fits: Mapping[str, gate3fit.FitResult]
) -> pd.DataFrame:
    """Intact protein remaining against DH: observed, and simulated one-by-one or with phi."""
    rows = []
    for enzyme, series in INTACT_SERIES.items():
        fit = fits[enzyme]
        phi = float(fit.values["phi"])
        variants: dict[str, EngineParams] = {}
        for allocation in ("shared", "per-chain"):
            for label, value in (("one-by-one", 0.0), ("fitted phi", phi)):
                params = gate3fit.with_allocation(fit.params, enzyme, allocation)
                variants[f"{allocation}, {label}"] = gate3fit.with_phi(params, enzyme, value)
        for sample in samples.values():
            if sample.series not in series or sample.dh_percent <= 0:
                continue
            chain = sample.chains[0].chain_id
            row: dict[str, Any] = {
                "enzyme": enzyme,
                "series": sample.series,
                "sample": sample.sample_id,
                "dh_percent": sample.dh_percent,
                "dh_status": sample.dh_status,
                "fit_data": sample.series in ("wpi1_ph8", "pepsin-ph2"),
                "phi_fitted": phi,
                "intact_observed": gate3.intact_fraction(sample),
            }
            for name, params in variants.items():
                row[f"intact_model_{name}"] = gate3.simulate(sample, params, "model").intact[chain]
            rows.append(row)
    return pd.DataFrame(rows)


def run_fitted(resamples: int | None = None, *, full: bool = False) -> Path:
    """Stage 2: every fit on its own data, then the evaluations under both parameter sets.

    full (stage 3) adds the refit on all calibration data checked against the fitted preset,
    the sensitivity table, the figure and the numbers the simulator cannot see.
    """
    config = gate3.load_config()
    resamples = resamples or int(config["bootstrap"]["resamples"])
    samples = gate3.all_samples()
    evaluations = gate3.expand(config["evaluations"], samples)
    run = runs.start_run(
        EXPERIMENT,
        {"stage": "all" if full else "fitted", "resamples": resamples, "gate3": config},
        seed=int(config["seed"]),
    )
    _record_inputs(run)
    fits = gate3fit.fit_all(samples)
    sets = {"unfitted": gate3.unfitted_params(), "fitted": gate3fit.fitted_params(fits)}
    rows, per_sample, verdicts = [], [], {}
    cache: dict[tuple[Any, ...], gate3.Simulated] = {}
    for label, params in sets.items():
        scored, per = gate3.run_evaluations(
            evaluations,
            samples,
            params,
            resamples=resamples,
            seed=int(config["seed"]),
            label=label,
            cache=cache,
        )
        rows.append(scored)
        per_sample.append(per)
        verdicts[label] = gate3.verdict(scored)
    table = pd.concat(rows, ignore_index=True)
    tables = {
        "samples": gate3.sample_table(samples),
        "evaluations": table,
        "per_sample": pd.concat(per_sample, ignore_index=True),
        **fit_tables(fits),
        "intact": intact_table(samples, fits),
    }
    extra: dict[str, Any] = {
        "verdict": verdicts,
        "fitted_params": {name: fit.params.to_dict() for name, fit in fits.items()},
    }
    if full:
        refits = gate3fit.refit_all(samples)
        refit = fit_tables(refits, REFIT_DATA)
        tables["refit"] = refit["fits"]
        tables["refit_summary"] = refit["fit_summary"]
        tables["refit_mechanism"] = refit["mechanism"]
        tables["preset_check"] = gate3report.preset_check(refits)
        sensitivity, scenario_verdicts = gate3report.sensitivity(
            evaluations, samples, sets["fitted"], int(config["seed"])
        )
        tables["sensitivity"] = sensitivity
        tables["sensitivity_verdicts"] = scenario_verdicts
        tables["cannot_see"] = gate3report.cannot_see(parameters.preset("fitted"))
        gate3report.figure(
            evaluations, samples, sets["fitted"], run.directory / "gate3_primary.png"
        )
    directory = _write(run, tables, extra)
    print_summary(table, verdicts)
    print(f"-> {directory}")
    return directory


def print_summary(rows: pd.DataFrame, verdicts: dict[str, Any]) -> None:
    columns = ["params_set", "evaluation", "tier", "statistic", "model", "complete"]
    columns += ["random-cleavage", "low_complete", "low_random-cleavage", "beats_both_nulls"]
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(rows[columns].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(json.dumps(verdicts, indent=2))
