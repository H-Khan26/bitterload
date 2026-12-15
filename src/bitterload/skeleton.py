"""Phase 1 walking skeleton: substrate + enzyme + DH in, baseline numbers per treatment out.

Every corpus treatment with a reported DH, a mapped substrate, a stated h_tot and a simulable
preparation is digested with the engine preset named in configs/skeleton.toml ("phase1" is the
exact rule-level engine) and given five baselines (DH, the
length-only bitter load, abundance-weighted Q, the hydrophobic-P1 share of cuts, and the bitter
load of complete digestion). Only the development study named in configs/skeleton.toml is
scored, through corpus.outcomes() with its default role. Results are exploratory.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bitterload import (
    baselines,
    corpus,
    digest,
    engine,
    enzymes,
    parameters,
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


def protein_g_per_l(tasting: dict[str, Any]) -> float:
    """Protein per litre as tasted: % w/w at 1 kg/L times the isolate's protein fraction."""
    return float(tasting["percent_w_w"]) * 10.0 * float(tasting["protein_fraction"])


def untreated_dh(treatments: pd.DataFrame) -> dict[str, float]:
    """Each study's DH of its untreated isolate, where one is reported."""
    rows = treatments[
        (treatments["enzyme_preparation"] == "none") & treatments["dh_percent"].notna()
    ]
    return {
        str(study): float(group["dh_percent"].iloc[0]) for study, group in rows.groupby("study_id")
    }


def select(
    config: dict[str, Any], preparations: dict[str, enzymes.Preparation]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Treatments to predict, and every other treatment with the first reason it is skipped."""
    studies = corpus.studies().set_index("study_id")
    treatments = corpus.treatments()
    untreated = untreated_dh(treatments)
    keep, skipped = [], []
    for row in treatments.to_dict(orient="records"):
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
            (row["study_id"] not in config["tasting"], "no tasting concentration"),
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
        baseline_dh = untreated.get(str(row["study_id"]), float("nan"))
        keep.append(
            {
                **record,
                "substrate_config": config["substrates"][study["substrate"]],
                "preparation": preparation.key,
                "h_tot_reported": float(config["h_tot"][row["study_id"]]),
                "protein_g_per_l": protein_g_per_l(config["tasting"][row["study_id"]]),
                "untreated_dh_percent": baseline_dh,
                "dh_at_or_below_untreated": bool(row["dh_percent"] <= baseline_dh),
            }
        )
    return pd.DataFrame(keep), pd.DataFrame(skipped)


def predict(
    todo: pd.DataFrame,
    preparations: dict[str, enzymes.Preparation],
    bands: pd.DataFrame,
    params: parameters.EngineParams,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One prediction row and the per-chain diagnostics for every selected treatment."""
    chains: dict[str, list[Chain]] = {}
    complete: dict[tuple[str, str, float], float] = {}
    rows, diagnostics = [], []
    digester = engine.Engine(params)
    for row in todo.to_dict(orient="records"):
        name = row["substrate_config"]
        chains.setdefault(name, substrate.build(name))
        preparation = preparations[row["preparation"]]
        spec = digest.DigestSpec(name, preparation.key, row["dh_percent"], row["h_tot_reported"])
        result = digester.run(spec, chains[name], preparation)
        load = baselines.length_bitter_load(result.peptidome, bands, row["protein_g_per_l"])
        key = (name, preparation.key, row["protein_g_per_l"])
        if key not in complete:
            full = engine.Engine(params, complete=True).run(spec, chains[name], preparation)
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
                "untreated_dh_percent": row["untreated_dh_percent"],
                "dh_at_or_below_untreated": row["dh_at_or_below_untreated"],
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


def _dose_percent(text: Any) -> float | None:
    """E/S in percent from text such as "0.5%"; None when missing or in other units."""
    if not isinstance(text, str) or not text.strip().endswith("%"):
        return None
    try:
        return float(text.strip().rstrip("%"))
    except ValueError:
        return None


def _doses(rows: pd.DataFrame) -> dict[Any, float]:
    """Order key of each row's dose within one preparation; raises if doses cannot be ordered.

    A preparation with one dose text (missing included) is one dose group whatever the text.
    """
    raw = rows["e_s"].map(lambda v: v.strip() if isinstance(v, str) else None)
    if raw.nunique(dropna=False) == 1:
        return dict.fromkeys(rows.index, 0.0)
    parsed = raw.map(_dose_percent)
    bad = parsed.isna()
    if bad.any():
        raise ValueError(
            f"{rows['preparation'].iloc[0]} has several doses that cannot be ordered: "
            f"treatments {rows.loc[bad, 'treatment_id'].tolist()} "
            f"(e_s {sorted(set(raw[bad].fillna('missing')))})"
        )
    return {index: float(value) for index, value in parsed.items()}


def scoring_units(predictions: pd.DataFrame, study: str) -> dict[str, pd.DataFrame]:
    """One row per preparation at its longest time; a preparation tasted at several doses
    takes its highest dose in "primary" and its lowest in "lower_dose". Missing times,
    unorderable doses and duplicate (preparation, dose, time) rows are errors."""
    rows = predictions[predictions["study_id"] == study].copy()
    times = pd.to_numeric(rows["time_min"], errors="coerce")
    if times.isna().any():
        raise ValueError(f"no usable time_min: {rows.loc[times.isna(), 'treatment_id'].tolist()}")
    doses: dict[Any, float] = {}
    for _, group in rows.groupby("preparation"):
        doses.update(_doses(group))
    rows["_time"] = times
    rows["_dose"] = pd.Series(doses)
    duplicated = rows.duplicated(["preparation", "_dose", "_time"], keep=False)
    if duplicated.any():
        raise ValueError(
            "duplicate (preparation, dose, time) rows: "
            f"{rows.loc[duplicated, 'treatment_id'].tolist()}"
        )
    longest_time = rows.groupby(["preparation", "_dose"])["_time"].transform("max")
    longest = rows[rows["_time"] == longest_time]
    units = {}
    for name, pick in (("primary", "idxmax"), ("lower_dose", "idxmin")):
        chosen = getattr(longest.groupby("preparation")["_dose"], pick)()
        units[name] = longest.loc[chosen].drop(columns=["_time", "_dose"])
    return units


def _stats_columns(prefix: str, result: rankstats.Association | None) -> dict[str, Any]:
    if result is None:
        nan = float("nan")
        result = rankstats.Association(
            n=0, rho=nan, low=nan, high=nan, p_value=nan, p_method="", bootstrap_valid=0
        )
    return {
        prefix: result.rho,
        f"{prefix}_low": result.low,
        f"{prefix}_high": result.high,
        f"{prefix}_p": result.p_value,
        f"{prefix}_p_method": result.p_method,
        f"{prefix}_bootstrap_valid": result.bootstrap_valid,
        f"{prefix}_missing": result.missing,
        f"{prefix}_note": result.note,
    }


def score(
    units: dict[str, pd.DataFrame], outcomes: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Spearman and partial Spearman given DH of each baseline against measured bitterness."""
    scored, table = [], []
    for unit, rows in units.items():
        joined = rows.merge(outcomes, on="treatment_id", how="left").sort_values("preparation")
        unmatched = joined.loc[joined["bitterness"].isna(), "treatment_id"].tolist()
        if unmatched:
            raise ValueError(f"no bitterness for scored treatments {unmatched}")
        scored.append(joined.assign(unit=unit))
        y = joined["bitterness"].to_numpy(dtype=float)
        dh = joined["dh_percent"].to_numpy(dtype=float)
        for baseline in BASELINES:
            x = joined[baseline].to_numpy(dtype=float)
            plain = rankstats.associate(x, y, seed=seed)
            partial = rankstats.associate(x, y, dh, seed=seed) if baseline != "dh_percent" else None
            same = bool(np.isfinite(x).all()) and bool(
                np.array_equal(rankstats.ranks(x), rankstats.ranks(dh))
            )
            table.append(
                {
                    "label": LABEL,
                    "unit": unit,
                    "baseline": baseline,
                    "n": plain.n,
                    **_stats_columns("spearman", plain),
                    **_stats_columns("partial_given_dh", partial),
                    "same_order_as_dh": same,
                }
            )
    return pd.concat(scored, ignore_index=True), pd.DataFrame(table)


def _verdict(row: pd.Series) -> str:
    if row["spearman_missing"]:
        return f"not computable: {row['spearman_missing']} missing"
    if row["baseline"] == "dh_percent":
        return "reference"
    if not np.isfinite(row["spearman"]):
        return "constant across treatments"
    if row["same_order_as_dh"]:
        return "same ranking as DH"
    if not np.isfinite(row["partial_given_dh"]):
        return "partial undefined"
    beyond = row["partial_given_dh_p"] < 0.05 and (
        row["partial_given_dh_low"] > 0 or row["partial_given_dh_high"] < 0
    )
    return "adds beyond DH" if beyond else "nothing shown beyond DH"


def scored_outcomes(study: str) -> pd.DataFrame:
    """Bitterness of one development study, read only through the corpus seal."""
    outcomes = corpus.outcomes()
    rows = outcomes.loc[outcomes["study_id"] == study, ["treatment_id", "bitterness"]]
    return rows.reset_index(drop=True)


def run() -> Path:
    config = load_config()
    params = parameters.preset(config["engine"]["preset"])
    preparations = enzymes.load()
    bands = baselines.length_thresholds(config["threshold_scheme"])
    todo, skipped = select(config, preparations)
    record = runs.start_run(
        "skeleton",
        {
            "label": LABEL,
            "skeleton": config,
            "engine": {**engine.Engine(params).describe(), "mechanism": "one-by-one"},
            "mass_shares": "equal per parent protein",
            "thresholds": bands.drop(columns=["quote"]).to_dict(orient="records"),
            "baselines": list(BASELINES),
            "rank_ties_significant_digits": rankstats.SIGNIFICANT_DIGITS,
            "partial_p": "freedman-lane",
        },
        seed=int(config["seed"]),
    )
    for file_name in ("studies.csv", "treatments.csv"):
        record.use("corpus", file_name)
    record.use(*baselines.THRESHOLDS)
    for name in sorted(set(todo["substrate_config"])):
        for path in substrate.source_files(name):
            record.use_file(path)

    predictions, diagnostics = predict(todo, preparations, bands, params)
    units = scoring_units(predictions, config["scored_study"])
    outcomes = record.use_frame(
        f"corpus.outcomes() development rows of {config['scored_study']}",
        scored_outcomes(config["scored_study"]),
    )
    scored, table = score(units, outcomes, int(config["seed"]))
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


def _interval(row: dict[Any, Any], prefix: str) -> str:
    if row[prefix + "_note"] and not np.isfinite(row[prefix]):
        return f"{row[prefix + '_note']:44s}"
    if not np.isfinite(row[prefix]):
        return f"{'-':44s}"
    return (
        f"{row[prefix]:+.2f} [{row[prefix + '_low']:+.2f}, {row[prefix + '_high']:+.2f}] "
        f"p={row[prefix + '_p']:.3f} {{{row[prefix + '_bootstrap_valid']}}}"
    ).ljust(44)


def _report(
    predictions: pd.DataFrame,
    skipped: pd.DataFrame,
    scored: pd.DataFrame,
    table: pd.DataFrame,
    config: dict[str, Any],
) -> None:
    print(f"EXPLORATORY skeleton run: {len(predictions)} predicted, {len(skipped)} skipped")
    counts = pd.concat(
        [
            predictions.groupby("study_id").size().rename("predicted"),
            skipped.groupby("study_id").size().rename("skipped"),
        ],
        axis=1,
    )
    print(counts.fillna(0).astype(int).to_string())
    for (study, reason), group in skipped.groupby(["study_id", "reason"], sort=True):
        print(f"  skipped {study}: {len(group)} x {reason}")
    for row in predictions[predictions["dh_at_or_below_untreated"]].to_dict(orient="records"):
        print(
            f"  DH at or below untreated: {row['treatment_id']} {row['preparation']} "
            f"{row['time_min']} min, DH {row['dh_percent']} <= {row['untreated_dh_percent']}"
        )
    columns = [
        "preparation", "e_s", "time_min", "dh_percent", "sum_dot", "q_weighted",
        "p1_bitter_fraction", "complete_sum_dot", "molar_fraction_unscored", "bitterness",
    ]  # fmt: skip
    for unit, rows in scored.groupby("unit", sort=False):
        print(f"\n{config['scored_study']} scoring rows ({unit}):")
        print(rows[columns].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    for unit, rows in table.groupby("unit", sort=False):
        methods = rows["partial_given_dh_p_method"].replace("", np.nan).dropna()
        print(
            f"\nBaselines against bitterness ({unit}; n = {rows['n'].iloc[0]})\n"
            f"  Spearman p: {rows['spearman_p_method'].iloc[0]}; partial p: "
            f"{methods.iloc[0] if len(methods) else '-'}\n"
            "  95% bootstrap percentile intervals; valid resamples in braces"
        )
        for row in rows.to_dict(orient="records"):
            print(
                f"  {row['baseline']:24s} {_interval(row, 'spearman')} "
                f"partial|DH {_interval(row, 'partial_given_dh')} {row['verdict']}"
            )
