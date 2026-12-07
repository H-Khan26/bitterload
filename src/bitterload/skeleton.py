"""Phase 1 walking skeleton: substrate + enzyme + DH in, baseline numbers per treatment out.

Every corpus treatment with a reported DH, a mapped substrate, a stated h_tot and a simulable
preparation is digested with the exact rule-level engine and given five baselines (DH, the
length-only bitter load, abundance-weighted Q, the hydrophobic-P1 share of cuts, and the bitter
load of complete digestion). Only the development study named in configs/skeleton.toml is
scored, through corpus.outcomes() with its default role. Results are exploratory.
"""

from __future__ import annotations

import tomllib
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from bitterload import (
    baselines,
    corpus,
    digest,
    enzymes,
    paths,
    rankstats,
    ruledigest,
    runs,
    substrate,
)
from bitterload.substrate import Chain

CONFIG = paths.CONFIGS / "skeleton.toml"
LABEL = "exploratory"
NOT_BOND_COUNTS = {"OPA-TCA"}  # DH methods that count free amino acids, not cleaved bonds
BASELINES = (
    "dh_percent",
    "sum_dot",
    "sum_dot_suprathreshold",
    "max_dot",
    "sum_log1p_dot",
    "sum_sqrt_dot",
    "q_weighted",
    "p1_bitter_fraction",
    "complete_sum_dot",
)


def load_config() -> dict[str, Any]:
    return tomllib.loads(CONFIG.read_text())


def _percent(text: Any) -> float:
    return float(str(text).strip().rstrip("%")) if isinstance(text, str) else float("nan")


def select(
    config: dict[str, Any], preparations: dict[str, enzymes.Preparation]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Treatments to predict, and every other treatment with the first reason it is skipped."""
    studies = corpus.studies().set_index("study_id")
    keep, skipped = [], []
    for row in corpus.treatments().to_dict(orient="records"):
        study = studies.loc[row["study_id"]]
        preparation = enzymes.resolve(row["enzyme_preparation"], preparations)
        reasons = [
            (row["role"] == "excluded", f"study role excluded: {study['role_reason']}"),
            (row["enzyme_preparation"] == "none", "untreated reference"),
            (pd.isna(row["dh_percent"]), "no reported DH"),
            (study["dh_method"] in NOT_BOND_COUNTS, f"DH by {study['dh_method']} is no bond count"),
            (
                study["substrate"] not in config["substrates"],
                f"no substrate config for '{study['substrate']}'",
            ),
            (row["study_id"] not in config["h_tot"], "no h_tot stated for the study's DH"),
            (row["study_id"] not in config["protein_g_per_l"], "no tasting concentration"),
            (preparation is None, "no enzyme definition matches the preparation"),
            (
                preparation is not None and not preparation.simulable,
                f"class {preparation.model_class if preparation else ''} preparation, "
                "not simulable",
            ),
        ]
        reason = next((text for failed, text in reasons if failed), None)
        record = dict(row)
        if reason is not None or preparation is None:
            skipped.append({**record, "reason": reason})
            continue
        keep.append(
            {
                **record,
                "substrate_config": config["substrates"][study["substrate"]],
                "preparation": preparation.key,
                "h_tot_reported": float(config["h_tot"][row["study_id"]]),
                "protein_g_per_l": float(config["protein_g_per_l"][row["study_id"]]),
            }
        )
    return pd.DataFrame(keep), pd.DataFrame(skipped)


def predict(
    todo: pd.DataFrame, preparations: dict[str, enzymes.Preparation], bands: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One prediction row and the per-chain diagnostics for every selected treatment."""
    chains: dict[str, list[Chain]] = {}
    complete: dict[tuple[str, str, float], float] = {}
    rows, diagnostics = [], []
    engine = ruledigest.RuleDigester()
    for row in todo.to_dict(orient="records"):
        name = row["substrate_config"]
        chains.setdefault(name, substrate.build(name))
        preparation = preparations[row["preparation"]]
        spec = digest.DigestSpec(name, preparation.key, row["dh_percent"], row["h_tot_reported"])
        result = engine.run(spec, chains[name], preparation)
        load = baselines.length_bitter_load(result.peptidome, bands, row["protein_g_per_l"])
        key = (name, preparation.key, row["protein_g_per_l"])
        if key not in complete:
            full = ruledigest.RuleDigester(complete=True).run(spec, chains[name], preparation)
            complete[key] = baselines.length_bitter_load(
                full.peptidome, bands, row["protein_g_per_l"]
            )["sum_dot"]
        totals = ruledigest.summary(result, row["h_tot_reported"])
        status = result.diagnostics["status"]
        rows.append(
            {
                "label": LABEL,
                "treatment_id": row["treatment_id"],
                "study_id": row["study_id"],
                "role": row["role"],
                "substrate": name,
                "enzyme_preparation": row["enzyme_preparation"],
                "preparation": preparation.key,
                "e_s": row["e_s"],
                "time_min": row["time_min"],
                "dh_percent": row["dh_percent"],
                "h_tot_reported": row["h_tot_reported"],
                "protein_g_per_l": row["protein_g_per_l"],
                **load,
                "q_weighted": baselines.q_weighted(result.peptidome),
                "p1_bitter_fraction": baselines.p1_bitter_fraction(
                    chains[name], preparation, result
                ),
                "complete_sum_dot": complete[key],
                "dh_reached_percent": totals["dh_reached_percent"],
                "peptides": int(totals["peptides"]),
                "saturated_chains": int((status == "saturated").sum()),
            }
        )
        diagnostics.append(result.diagnostics.assign(treatment_id=row["treatment_id"]))
    return pd.DataFrame(rows), pd.concat(diagnostics, ignore_index=True)


def scoring_units(predictions: pd.DataFrame, study: str) -> dict[str, pd.DataFrame]:
    """One row per preparation at its longest time; a preparation tasted at several doses
    takes its highest dose in "primary" and its lowest in "lower_dose"."""
    rows = predictions[predictions["study_id"] == study].copy()
    rows["_time"] = rows["time_min"].astype(float)
    rows["_dose"] = rows["e_s"].map(_percent)
    longest = rows[
        rows["_time"] == rows.groupby(["preparation", "_dose"])["_time"].transform("max")
    ]
    units = {}
    for name, pick in (("primary", "idxmax"), ("lower_dose", "idxmin")):
        chosen = getattr(longest.groupby("preparation")["_dose"], pick)()
        units[name] = longest.loc[chosen].drop(columns=["_time", "_dose"])
    return units


def score(units: dict[str, pd.DataFrame], seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Spearman and partial Spearman given DH of each baseline against measured bitterness."""
    outcomes = corpus.outcomes()[["treatment_id", "bitterness"]]
    scored, table = [], []
    for unit, rows in units.items():
        joined = rows.merge(outcomes, on="treatment_id", how="inner").sort_values("preparation")
        scored.append(joined.assign(unit=unit))
        for baseline in BASELINES:
            x = joined[baseline].to_numpy(dtype=float)
            y = joined["bitterness"].to_numpy(dtype=float)
            dh = joined["dh_percent"].to_numpy(dtype=float)
            plain = rankstats.associate(x, y, seed=seed)
            partial = rankstats.associate(x, y, dh, seed=seed) if baseline != "dh_percent" else None
            table.append(
                {
                    "label": LABEL,
                    "unit": unit,
                    "baseline": baseline,
                    "n": plain.n,
                    "spearman": plain.rho,
                    "spearman_low": plain.low,
                    "spearman_high": plain.high,
                    "spearman_p": plain.p_value,
                    "partial_given_dh": partial.rho if partial else np.nan,
                    "partial_low": partial.low if partial else np.nan,
                    "partial_high": partial.high if partial else np.nan,
                    "partial_p": partial.p_value if partial else np.nan,
                    "same_order_as_dh": bool(np.array_equal(stats.rankdata(x), stats.rankdata(dh))),
                    "p_method": plain.p_method,
                    "bootstrap_valid": plain.bootstrap_valid,
                }
            )
    return pd.concat(scored, ignore_index=True), pd.DataFrame(table)


def _verdict(row: pd.Series) -> str:
    if row["baseline"] == "dh_percent":
        return "reference"
    if not np.isfinite(row["spearman"]):
        return "constant across treatments"
    if row["same_order_as_dh"]:
        return "same ranking as DH"
    if not np.isfinite(row["partial_given_dh"]):
        return "undefined"
    beyond = row["partial_p"] < 0.05 and (row["partial_low"] > 0 or row["partial_high"] < 0)
    return "adds beyond DH" if beyond else "nothing shown beyond DH"


def run() -> Path:
    config = load_config()
    preparations = enzymes.load()
    bands = baselines.length_thresholds(config["threshold_scheme"])
    todo, skipped = select(config, preparations)
    record = runs.start_run(
        "skeleton",
        {
            "label": LABEL,
            "skeleton": config,
            "engine": {**asdict(ruledigest.RuleDigester()), "mechanism": ruledigest.MECHANISM},
            "mass_shares": "equal per parent protein",
            "thresholds": bands.drop(columns=["quote"]).to_dict(orient="records"),
            "baselines": list(BASELINES),
        },
        seed=int(config["seed"]),
    )
    for file_name in ("studies.csv", "treatments.csv", "outcomes.csv"):
        record.use("corpus", file_name)
    record.use(*baselines.THRESHOLDS)
    for name in sorted(set(todo["substrate_config"])):
        for path in substrate.source_files(name):
            record.use_file(path)

    predictions, diagnostics = predict(todo, preparations, bands)
    units = scoring_units(predictions, config["scored_study"])
    scored, table = score(units, int(config["seed"]))
    table["verdict"] = table.apply(_verdict, axis=1)

    out = record.directory
    predictions.to_csv(out / "predictions.csv", index=False)
    skipped.assign(label=LABEL)[
        ["label", "treatment_id", "study_id", "enzyme_preparation", "dh_percent", "reason"]
    ].to_csv(out / "skipped.csv", index=False)
    diagnostics.to_csv(out / "diagnostics.csv", index=False)
    scored.assign(label=LABEL).to_csv(out / "scored.csv", index=False)
    table.to_csv(out / "baselines.csv", index=False)
    record.write_record()
    _report(predictions, skipped, scored, table, config)
    print(f"-> {out}")
    return out


def _report(
    predictions: pd.DataFrame,
    skipped: pd.DataFrame,
    scored: pd.DataFrame,
    table: pd.DataFrame,
    config: dict[str, Any],
) -> None:
    print(
        f"EXPLORATORY skeleton run: {len(predictions)} treatments predicted, {len(skipped)} skipped"
    )
    for (study, reason), group in skipped.groupby(["study_id", "reason"], sort=True):
        print(f"  skipped {study}: {len(group)} x {reason}")
    pd.set_option("display.width", 200)
    for unit, rows in scored.groupby("unit", sort=False):
        print(f"\n{config['scored_study']} scoring rows ({unit}):")
        print(
            rows[
                [
                    "preparation",
                    "e_s",
                    "time_min",
                    "dh_percent",
                    "sum_dot",
                    "q_weighted",
                    "p1_bitter_fraction",
                    "complete_sum_dot",
                    "molar_fraction_unscored",
                    "bitterness",
                ]
            ].to_string(index=False, float_format=lambda v: f"{v:.4g}")
        )
    for unit, rows in table.groupby("unit", sort=False):
        print(
            f"\nBaselines against bitterness ({unit}; n = {rows['n'].iloc[0]}, "
            f"{rows['p_method'].iloc[0]} permutation p, 95% bootstrap percentile interval):"
        )
        for row in rows.to_dict(orient="records"):
            partial = (
                f"partial|DH {row['partial_given_dh']:+.2f} [{row['partial_low']:+.2f}, "
                f"{row['partial_high']:+.2f}] p={row['partial_p']:.3f}"
                if np.isfinite(row["partial_given_dh"])
                else "partial|DH -"
            )
            print(
                f"  {row['baseline']:24s} rho {row['spearman']:+.2f} [{row['spearman_low']:+.2f}, "
                f"{row['spearman_high']:+.2f}] p={row['spearman_p']:.3f}   {partial}   "
                f"{row['verdict']}"
            )
