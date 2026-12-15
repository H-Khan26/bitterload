"""Gate 3 runs: every evaluation of configs/gate3.toml scored and recorded under results/.

    bitterload gate3 --stage unfitted   the phase3 preset on every evaluation (stage 1)

Each run folder holds samples.csv (the observed side as data), evaluations.csv (one row per
evaluation and statistic: model, nulls and controls, bootstrap differences), per_sample.csv
and verdict.json (the pass rule over the primary rows).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from bitterload import gate3, paths, peptidome, runs, substrate, thesis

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


def print_summary(rows: pd.DataFrame, verdicts: dict[str, Any]) -> None:
    columns = ["params_set", "evaluation", "tier", "statistic", "model", "complete"]
    columns += ["random-cleavage", "low_complete", "low_random-cleavage", "beats_both_nulls"]
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(rows[columns].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(json.dumps(verdicts, indent=2))
