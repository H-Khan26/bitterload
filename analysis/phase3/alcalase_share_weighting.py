"""Post hoc sensitivity, outside Gate 3: how much the fitted Alcalase share depends on weighting.

Nothing here enters the gate: the rule, the committed runs and the verdict stay as they are.

The committed fit weights every observed cut site by the MS1 intensity of the peptides that end
there. In the potato Alcalase samples cuts after E or D carry about two thirds of that intensity
but only about a quarter of the distinct sites, so the fitted glutamyl endopeptidase share (0.77,
0.90 and 0.85 against a start of 0.10) may mostly reflect the weighting. This refits the share
and the subtilisin P1 factors with every distinct observed site weighted equally.

Equal weights. Observed: each distinct (chain, bond) site weighs 1. Simulated: a site counted
once is a detection call, so each simulated site's molar weight w becomes a detection probability
q = 1 - exp(-w / tau), with tau solved per sample so that the expected number of detected
simulated sites equals the observed number of distinct sites (matching identification depth).
The equal-weight site loss and the equal-weight G3a are the committed statistics with these
weights in place of intensities and molar weights.

Everything else is as in the committed fit: Alcalase_1 and Alcalase_3, the detectable window,
shrinkage 0.01 on log factors, share on the logit scale in [0.01, 0.99] without shrinkage, the
S01.271 factors of the Butre fit (pH 8 for the two leave-one-class-out folds, pH 7-9 for all
classes, as committed), allocation shared, phi 0.

Three fits: patatin sites (tested on the other classes), the other classes (tested on patatin),
all classes (scored in sample; no fold is held out). Three settings each: the fit start (share
0.10, subtilisin factors 1, S01.271 from the Butre fit), the committed intensity fit, and the
equal-weight fit. G3a is scored for the model, complete digestion and random cleavage under the
intensity rule and the equal-weight version, with percentile lower bounds of null minus model
(2000 resamples of observed sites). The grid gives the site loss (no shrinkage) against the
share from 0.05 to 0.95 with the subtilisin factors at 1, under each weighting.

Writes fits.csv, g3a.csv and grid.csv to a run folder.

    uv run python analysis/phase3/alcalase_share_weighting.py results/phase3/gate3/<final run>
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize

from bitterload import gate3, gate3fit, parameters, runs
from bitterload.gate3 import Profile
from bitterload.parameters import EngineParams
from bitterload.specificity import SiteModel

KEY = "alcalase/subtilisin Carlsberg"
RESIDUES = gate3fit.RULE_RESIDUES["subtilisin-P1"]
NULLS = ("complete", "random-cleavage")
RESAMPLES = 2000
GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)
FITS = {
    # name: (fit classes, held-out classes or None, committed params source)
    "fit-patatin": ("patatin", "not patatin", "alcalase-fit-patatin"),
    "fit-rest": ("not patatin", "patatin", "alcalase-fit-rest"),
    "all-classes": (None, None, "preset fitted"),
}


# ---- Equal weights -----------------------------------------------------------------------------


def site_table(profile: Profile) -> pd.Series:
    """Weight per distinct (chain, bond)."""
    return pd.Series(profile.site_weights).groupby([profile.site_chain, profile.site_bond]).sum()


def detection_tau(weights: np.ndarray, target: int) -> float:
    """tau with sum(1 - exp(-w / tau)) = target; 0 when every site must be detected."""
    weights = weights[weights > 0]
    if target >= len(weights):
        return 0.0
    gap = lambda tau: float((-np.expm1(-weights / tau)).sum()) - target  # noqa: E731
    low, high = weights.min() * 1e-6, weights.max()
    while gap(high) > 0:
        high *= 10.0
    return float(optimize.brentq(gap, low, high, rtol=1e-12))


def equalised(observed: Profile, simulated: Profile) -> tuple[Profile, Profile]:
    """Observed sites at weight 1; simulated sites at their detection probability."""
    n_observed = len(site_table(observed))
    tau = detection_tau(simulated.site_weights, n_observed)
    q = (
        (simulated.site_weights > 0).astype(float)
        if tau == 0.0
        else -np.expm1(-simulated.site_weights / tau)
    )
    # A distinct site may hold two residue pairs (variants); each keeps an equal part of 1.
    keys = list(zip(observed.site_chain, observed.site_bond, strict=True))
    counts = pd.Series(keys).map(pd.Series(keys).value_counts()).to_numpy(dtype=float)
    return replace(observed, site_weights=1.0 / counts), replace(simulated, site_weights=q)


class EqualProblem(gate3fit.Problem):
    """The committed fit problem with the site loss under equal weights."""

    def site_loss(self, params: EngineParams) -> float:
        values = []
        for o, p in zip(self.observed, self._profiles(params), strict=True):
            if o.sites:
                values.append(gate3.site_jsd(*equalised(o, p)))
        return float(np.mean(values))


# ---- Parameters --------------------------------------------------------------------------------


def base_params(source: str, committed: dict) -> EngineParams:
    if source == "preset fitted":
        return parameters.preset("fitted")
    return EngineParams.from_dict(committed[source])


def build(base: EngineParams, values: dict[str, float]) -> EngineParams:
    source = "post hoc sensitivity (analysis/phase3/alcalase_share_weighting.py)"
    params = gate3fit.with_factors(
        base, KEY, SiteModel(mode="rule"), gate3fit.factor_tables(values), source
    )
    return gate3fit.with_glu_share(params, values["share"], source)


def committed_values(params: EngineParams) -> dict[str, float]:
    model = params.models[KEY]
    assert isinstance(model, SiteModel)
    values = {f"P1:{r}": float(model.factors.get("P1", {}).get(r, 1.0)) for r in RESIDUES}
    stage = next(s for s in params.plans["alcalase"] if s.kind == "endo")
    assert stage.shares is not None
    values["share"] = float(stage.shares[gate3fit.GLU])
    return values


# ---- Scoring -----------------------------------------------------------------------------------


def score(samples: list, params: EngineParams, seed: int) -> dict[str, float]:
    """G3a under both weightings for model and nulls, with percentile lower bounds."""
    results = [gate3.evaluate_sample(s, params, comparators=("model", *NULLS)) for s in samples]
    rng = np.random.default_rng(seed)
    out: dict[str, float] = {}
    for weighting in ("intensity", "equal"):
        point = {n: [] for n in ("model", *NULLS)}
        draws = {n: np.zeros(RESAMPLES) for n in ("model", *NULLS)}
        for r in results:
            if weighting == "intensity":
                obs, sims = r.observed, r.simulated
            else:
                pairs = {n: equalised(r.observed, p) for n, p in r.simulated.items()}
                obs = pairs["model"][0]
                sims = {n: pair[1] for n, pair in pairs.items()}
            counts = rng.multinomial(obs.sites, np.full(obs.sites, 1 / obs.sites), size=RESAMPLES)
            boot = gate3.bootstrap_g3a(obs, sims, counts.astype(float))
            for n, values in point.items():
                values.append(gate3.g3a(obs, sims[n]))
                draws[n] += boot[n] / len(results)
        for n, values in point.items():
            out[f"g3a_{weighting}_{n}"] = float(np.mean(values))
        for n in NULLS:
            low = float(np.percentile(draws[n] - draws["model"], 2.5))
            out[f"g3a_{weighting}_low_{n}"] = low
        out[f"g3a_{weighting}_beats_both"] = all(out[f"g3a_{weighting}_low_{n}"] > 0 for n in NULLS)
    return out


def main(final_run: Path) -> None:
    committed = json.loads((final_run / "fitted_params.json").read_text())
    config = gate3.load_config()
    fit_config = config["fits"]
    samples = gate3.all_samples()
    ids = ("Alcalase_1", "Alcalase_3")
    run = runs.start_run(
        "phase3/alcalase_share_weighting",
        {"final_run": str(final_run), "resamples": RESAMPLES, "grid": GRID.tolist()},
        seed=int(config["seed"]),
    )
    run.use_file(final_run / "fitted_params.json")
    run.use_file(Path(__file__))
    fit_rows, g3a_rows, grid_rows = [], [], []
    for name, (fit_classes, test_classes, source) in FITS.items():
        base = base_params(source, committed)
        fit_samples = [samples[i].restricted(fit_classes, None) for i in ids]
        test_samples = [samples[i].restricted(test_classes, None) for i in ids]
        intensity = gate3fit.Problem(fit_samples)
        equal = EqualProblem(fit_samples)
        start = {f"P1:{r}": 1.0 for r in RESIDUES} | {"share": 0.1}
        blocks = [gate3fit.Block("P1", "P1", RESIDUES)]
        fitted_equal, objective, _ = gate3fit.fit_blocks(
            equal, lambda v, b=base: build(b, v), blocks, start, share=True, config=fit_config
        )
        settings = {
            "start (share 0.10)": start,
            "intensity fit (committed)": committed_values(base)
            if source != "preset fitted"
            else committed_values(parameters.preset("fitted")),
            "equal-weight fit": fitted_equal,
        }
        for label, values in settings.items():
            params = build(base, values)
            fit_rows.append(
                {
                    "fit": name,
                    "fit_classes": fit_classes or "all",
                    "setting": label,
                    **{k: round(v, 4) for k, v in values.items()},
                    "site_loss_intensity": intensity.site_loss(params),
                    "site_loss_equal": equal.site_loss(params),
                    "distinct_observed_sites": intensity.counts()[0],
                }
            )
            g3a_rows.append(
                {
                    "fit": name,
                    "scored_on": test_classes or "all classes (in sample)",
                    "setting": label,
                    "share": round(values["share"], 4),
                    **score(test_samples, params, int(config["seed"])),
                }
            )
        ones = {f"P1:{r}": 1.0 for r in RESIDUES}
        for share in GRID:
            params = build(base, ones | {"share": float(share)})
            grid_rows.append(
                {
                    "fit": name,
                    "share": float(share),
                    "site_loss_intensity": intensity.site_loss(params),
                    "site_loss_equal": equal.site_loss(params),
                }
            )
        print(f"{name}: equal-weight share {fitted_equal['share']:.4f} (objective {objective:.4f})")
    tables = {
        "fits": pd.DataFrame(fit_rows),
        "g3a": pd.DataFrame(g3a_rows),
        "grid": pd.DataFrame(grid_rows),
    }
    for table_name, table in tables.items():
        table.to_csv(run.directory / f"{table_name}.csv", index=False)
    run.write_record()
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        for table in tables.values():
            print(table.round(4).to_string(index=False))
    print(f"-> {run.directory}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
