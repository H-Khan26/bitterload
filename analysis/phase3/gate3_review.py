"""Two post hoc readings of the Gate 3 primary evaluations. Neither changes the gate rule.

1. Interval method. The rule takes the percentile lower bound of (null - model). This recomputes
   every primary call with the bootstrap draws kept and adds the basic and the bias-corrected
   lower bounds, then applies the pass rule under each method.
2. Whey hold-out. The Glu-specific protease is fitted at pH 8 and tested at pH 7 and 9 on the
   same protein. This scores G3a for the rule with nothing fitted, with Glu only, with the fitted
   Asp factor only and with the full fit.

Writes interval_methods.csv, interval_verdicts.csv and whey_variants.csv to a run folder.

    uv run python analysis/phase3/gate3_review.py results/phase3/gate3/<final run>
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from bitterload import gate3, gate3fit, parameters, runs
from bitterload.parameters import EngineParams
from bitterload.specificity import SiteModel

NULLS = ("complete", "random-cleavage")
METHODS = ("percentile", "basic", "bias_corrected")


def lower_bounds(draws: np.ndarray, point: float) -> dict[str, float]:
    low, high = np.percentile(draws, [2.5, 97.5])
    below = (draws < point).mean() + 0.5 * (draws == point).mean()
    z0 = norm.ppf(np.clip(below, 1e-6, 1 - 1e-6))
    return {
        "percentile": float(low),
        "basic": float(2 * point - high),
        "bias_corrected": float(np.percentile(draws, 100 * norm.cdf(2 * z0 + norm.ppf(0.025)))),
    }


def interval_rows(label, params, config, samples) -> pd.DataFrame:
    resamples = int(config["bootstrap"]["resamples"])
    primary = [e for e in gate3.expand(config["evaluations"], samples) if e.tier == "primary"]
    rows = []
    for ev in primary:
        results = []
        for sample_id in ev.samples:
            sample = samples[sample_id].restricted(ev.classes, ev.region)
            if sample.dh_percent > 0:
                results.append(gate3.evaluate_sample(sample, params[ev.params]))
        rng = np.random.default_rng([int(config["seed"]), *[ord(c) for c in ev.id]])
        for statistic in ev.statistics:
            g3a = statistic == "g3a"
            score = gate3.g3a if g3a else gate3.g3b
            boot = gate3.bootstrap_g3a if g3a else gate3.bootstrap_g3b
            size = (lambda r: r.observed.sites) if g3a else (lambda r: r.observed.peptides)
            usable = [r for r in results if size(r) > 0]
            names = ("model", *NULLS)
            point = {
                n: np.nanmean([score(r.observed, r.simulated[n]) for r in usable]) for n in names
            }
            draws = {n: np.zeros(resamples) for n in names}
            for r in usable:
                counts = gate3._resample_counts(size(r), resamples, rng)
                drawn = boot(r.observed, r.simulated, counts)
                for n in names:
                    draws[n] += drawn[n] / len(usable)
            row = {
                "params_set": label,
                "evaluation": ev.id,
                "tier": ev.tier,
                "statistic": statistic,
                "substrate": ev.substrate,
                "model": point["model"],
            }
            for null in NULLS:
                diff = float(point[null] - point["model"])
                row[f"diff_{null}"] = diff
                for method, low in lower_bounds(draws[null] - draws["model"], diff).items():
                    row[f"low_{null}_{method}"] = low
            rows.append(row)
    return pd.DataFrame(rows)


def verdicts(rows: pd.DataFrame) -> pd.DataFrame:
    out = []
    for label, part in rows.groupby("params_set", sort=False):
        for method in METHODS:
            judged = part.copy()
            for null in NULLS:
                judged[f"beats_{null}"] = judged[f"low_{null}_{method}"] > 0
            for control in gate3.CONTROLS:
                judged[f"beats_{control}"] = False
            judged["beats_both_nulls"] = judged[[f"beats_{n}" for n in NULLS]].all(axis=1)
            v = gate3.verdict(judged)
            out.append(
                {
                    "params_set": label,
                    "interval": method,
                    "rule": method == "percentile",
                    "g3a_passes": v["g3a"]["passes"],
                    "g3a_substrates": "; ".join(v["g3a"]["substrates_beating_both_nulls"]),
                    "g3a_beats_both": v["g3a"]["beats_both_nulls"],
                    "g3b_passes": v["g3b"]["passes"],
                    "g3b_substrates": "; ".join(v["g3b"]["substrates_beating_both_nulls"]),
                    "g3b_beats_both": v["g3b"]["beats_both_nulls"],
                    "gate3_passes": v["gate3_passes"],
                }
            )
    return pd.DataFrame(out)


def whey_rows(fitted: EngineParams, config, samples) -> pd.DataFrame:
    base = parameters.preset("phase3")
    model = fitted.models["S01.271"]

    def variant(factors, phi=0.0, allocation="shared"):
        p = gate3fit.with_factors(base, "S01.271", SiteModel(mode="rule"), factors, "review")
        return gate3fit.with_phi(gate3fit.with_allocation(p, "blp", allocation), "blp", phi)

    asp = {"P1": {"D": model.factors["P1"]["D"]}}
    variants = {
        "nothing fitted": variant({}),
        "Glu only": variant({"P1": {"D": 1e-6}}),
        "fitted Asp factor only": variant(asp),
        "fitted": fitted,
    }
    evaluations = [
        e for e in gate3.expand(config["evaluations"], samples) if e.id in ("blp-ph7", "blp-ph9")
    ]
    frames = []
    for name, params in variants.items():
        rows, _ = gate3.run_evaluations(
            evaluations,
            samples,
            {"blp": params},
            resamples=int(config["bootstrap"]["resamples"]),
            seed=int(config["seed"]),
            label=name,
            comparators=("model", *NULLS),
        )
        frames.append(rows[rows["statistic"] == "g3a"])
    keep = ["params_set", "evaluation", "model", *NULLS]
    keep += [f"{k}_{n}" for n in NULLS for k in ("diff", "low", "beats")] + ["beats_both_nulls"]
    return pd.concat(frames)[keep].rename(columns={"params_set": "variant"})


def main() -> None:
    source = Path(sys.argv[1])
    config = gate3.load_config()
    samples = gate3.all_samples()
    fitted = gate3.unfitted_params()
    for name, value in json.loads((source / "fitted_params.json").read_text()).items():
        fitted[name] = EngineParams.from_dict(value)

    run = runs.start_run(
        "phase3/gate3_review",
        {"gate3": config, "source_run": source.name},
        seed=int(config["seed"]),
    )
    run.use_file((source / "fitted_params.json").resolve())
    intervals = pd.concat(
        [
            interval_rows("unfitted", gate3.unfitted_params(), config, samples),
            interval_rows("fitted", fitted, config, samples),
        ]
    )
    committed = pd.read_csv(source / "evaluations.csv")
    committed = committed[committed["tier"] == "primary"]
    merged = intervals.merge(
        committed, on=["params_set", "evaluation", "statistic"], suffixes=("", "_run")
    )
    for null in NULLS:
        gap = (merged[f"low_{null}_percentile"] - merged[f"low_{null}"]).abs().max()
        print(f"largest gap to the committed percentile bound, {null}: {gap:.2e}")
    intervals.to_csv(run.directory / "interval_methods.csv", index=False)
    table = verdicts(intervals)
    table.to_csv(run.directory / "interval_verdicts.csv", index=False)
    whey_rows(fitted["blp"], config, samples).to_csv(
        run.directory / "whey_variants.csv", index=False
    )
    run.write_record()
    print(table.to_string(index=False))
    print(run.directory)


if __name__ == "__main__":
    main()
