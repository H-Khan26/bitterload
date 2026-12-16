"""Gate 3 fits: the free parameters of configs/gate3.toml [fits], each on its fit data only.

Losses (fixed in configs/gate3.toml):
  site loss    mean over the fit samples of the Jensen-Shannon divergence between observed and
               simulated weight distributions over distinct (chain, bond) sites of the fit
               proteins (gate3.site_jsd), plus lambda x sum of squared log factors
  length loss  mean over the fit samples of G3b (molar sets; intact protein included)

Parameters: site factors on the natural log scale (L-BFGS-B, finite differences, bounded),
the Alcalase glutamyl endopeptidase share on the logit scale (no shrinkage), phi by a bounded
scalar search on the length loss, allocation by comparing the length loss of both choices.
Order: allocation and phi on the starting factors; factors given phi; phi again; factors again.

Factor blocks only reweight sites the component's rule already allows (mode "rule" or "mask"),
so only residues the rule admits at a position are free; one overall scale of a component's
factors is absorbed by the exposure and pinned by the shrinkage.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from scipy import optimize

from bitterload import gate3, parameters, specificity
from bitterload.gate3 import Observed, Profile
from bitterload.parameters import EngineParams, Stage
from bitterload.specificity import SiteModel

GLU = "glutamyl endopeptidase BL"
SUBTILISIN = "subtilisin Carlsberg"
RULE_RESIDUES = {
    "blp-P1": "D",  # E fixed at 1
    "subtilisin-P1": "FWYMLASK",
    "bacillolysin-P1'": "ILVF",
}


@dataclass(frozen=True)
class Block:
    """Free log factors of one model at one position for the listed residues."""

    name: str
    position: str
    residues: str


@dataclass
class FitResult:
    name: str
    params: EngineParams
    values: dict[str, float]
    start: dict[str, float]
    loss: dict[str, float]  # named loss values along the fit
    free_parameters: int
    observed_sites: int  # distinct (chain, bond, P1, P1') sites over the fit samples
    observed_site_units: int  # site entries summed over fit samples
    observed_peptides: int
    notes: list[str] = field(default_factory=list)
    comparison: list[dict[str, Any]] = field(default_factory=list)  # allocation x phi table


class Problem:
    """The fit samples of one fit, their observed profiles, and the two losses."""

    def __init__(self, samples: list[Observed]):
        self.samples = samples
        self.observed = [gate3.observed_profile(s) for s in samples]

    def _profiles(self, params: EngineParams) -> list[Profile]:
        return [
            gate3.simulated_profile(s, gate3.simulate(s, params, "model")) for s in self.samples
        ]

    def site_loss(self, params: EngineParams) -> float:
        values = [
            gate3.site_jsd(o, p)
            for o, p in zip(self.observed, self._profiles(params), strict=True)
            if o.sites
        ]
        return float(np.mean(values))

    def length_loss(self, params: EngineParams) -> float:
        values = [
            gate3.g3b(o, p)
            for o, p in zip(self.observed, self._profiles(params), strict=True)
            if o.peptides
        ]
        return float(np.mean(values))

    def counts(self) -> tuple[int, int, int]:
        keys = set()
        units = peptides = 0
        for o in self.observed:
            keys |= set(zip(o.site_chain, o.site_bond, o.p1, o.p1_prime, strict=True))
            units += o.sites
            peptides += o.peptides
        return len(keys), units, peptides


# ---- Parameter surgery ------------------------------------------------------------------------


def with_factors(
    params: EngineParams,
    key: str,
    base: SiteModel,
    factors: Mapping[str, Mapping[str, float]],
    source: str,
) -> EngineParams:
    merged = {p: dict(c) for p, c in base.factors.items()}
    for position, column in factors.items():
        merged.setdefault(position, {}).update(column)
    model = replace(base, factors=merged, status="fitted", source=source)
    return replace(params, models={**params.models, key: model})


def _endo_stages(params: EngineParams, enzyme: str) -> tuple[Stage, ...]:
    return params.plans.get(enzyme, (Stage(),))


def with_phi(params: EngineParams, enzyme: str, phi: float) -> EngineParams:
    """phi of the enzyme's endo stages; BLP has no plan, so it takes the default phi."""
    if enzyme == "blp":
        return replace(params, intact_fraction=phi)
    stages = tuple(
        replace(s, intact_fraction=phi) if s.kind == "endo" else s
        for s in _endo_stages(params, enzyme)
    )
    return replace(params, plans={**params.plans, enzyme: stages})


def with_allocation(params: EngineParams, enzyme: str, allocation: str) -> EngineParams:
    if enzyme == "blp":
        return replace(params, allocation=allocation)
    stages = tuple(replace(s, allocation=allocation) for s in _endo_stages(params, enzyme))
    return replace(params, plans={**params.plans, enzyme: stages})


def with_glu_share(params: EngineParams, share: float, source: str) -> EngineParams:
    stages = tuple(
        replace(s, shares={SUBTILISIN: 1.0 - share, GLU: share}, status="fitted", source=source)
        if s.kind == "endo"
        else s
        for s in params.plans["alcalase"]
    )
    return replace(params, plans={**params.plans, "alcalase": stages})


# ---- Optimisers -------------------------------------------------------------------------------


def fit_phi(loss: Callable[[float], float], bounds: tuple[float, float], tol: float) -> float:
    """phi minimising a one-dimensional loss; the lower bound wins a tie."""
    result = optimize.minimize_scalar(loss, bounds=bounds, method="bounded", options={"xatol": tol})
    best = float(result.x)
    return bounds[0] if loss(bounds[0]) <= loss(best) else best


def fit_blocks(
    problem: Problem,
    build: Callable[[dict[str, float]], EngineParams],
    blocks: list[Block],
    start: dict[str, float],
    *,
    share: bool,
    config: Mapping[str, Any],
) -> tuple[dict[str, float], float, float]:
    """L-BFGS-B over log factors (and a logit share); returns values, loss and site loss."""
    names = [f"{b.position}:{r}" for b in blocks for r in b.residues]
    if share:
        names.append("share")
    bound = float(config["log_factor_bound"])
    low, high = (float(v) for v in config["share_bounds"])
    lam = float(config["shrinkage_lambda"])

    def unpack(x: np.ndarray) -> dict[str, float]:
        values = {}
        for name, v in zip(names, x, strict=True):
            values[name] = (
                float(1.0 / (1.0 + math.exp(-v))) if name == "share" else float(math.exp(v))
            )
        return values

    def objective(x: np.ndarray) -> float:
        values = unpack(x)
        penalty = lam * sum(v * v for n, v in zip(names, x, strict=True) if n != "share")
        return problem.site_loss(build(values)) + penalty

    def pack(values: dict[str, float]) -> np.ndarray:
        x = []
        for name in names:
            v = values.get(name, 1.0)
            x.append(math.log(v / (1.0 - v)) if name == "share" else math.log(v))
        return np.array(x)

    logit = (math.log(low / (1 - low)), math.log(high / (1 - high)))
    result = optimize.minimize(
        objective,
        pack(start),
        method="L-BFGS-B",
        bounds=[logit if n == "share" else (-bound, bound) for n in names],
        options={"maxiter": int(config["maxiter"])},
    )
    values = unpack(result.x)
    return values, float(result.fun), problem.site_loss(build(values))


def factor_tables(values: Mapping[str, float]) -> dict[str, dict[str, float]]:
    tables: dict[str, dict[str, float]] = {}
    for name, value in values.items():
        if name == "share":
            continue
        position, residue = name.split(":")
        tables.setdefault(position, {})[residue] = value
    return tables


# ---- The fits ---------------------------------------------------------------------------------


def _samples(
    samples: Mapping[str, Observed],
    evaluations: Mapping[str, gate3.Evaluation],
    ids: list[str],
    classes: str | None,
) -> list[Observed]:
    """The fit samples of the named evaluations, restricted to some protein classes."""
    return [
        samples[i].restricted(classes, evaluations[e].region)
        for e in ids
        for i in evaluations[e].samples
        if samples[i].dh_percent > 0
    ]


def _pepsin_length(problem: Problem, params: EngineParams, phi: float) -> float:
    return problem.length_loss(with_phi(params, "pepsin", phi))


def fit_pepsin(
    samples: Mapping[str, Observed],
    evaluations: Mapping[str, gate3.Evaluation],
    on: list[str] | None = None,
) -> FitResult:
    """phi of pepsin on the length loss; `on` overrides the fit evaluations of the config."""
    config = gate3.load_config()["fits"]
    spec = gate3.load_config()["fits"]["pepsin"]
    on = on or list(spec["evaluations"])
    problem = Problem(_samples(samples, evaluations, on, None))
    base = parameters.preset("phase3")
    bounds = (float(config["phi_bounds"][0]), float(config["phi_bounds"][1]))
    comparison = []
    for allocation in config["allocation_choices"]:
        params = with_allocation(base, "pepsin", allocation)
        loss0 = problem.length_loss(params)
        phi = fit_phi(
            functools.partial(_pepsin_length, problem, params),
            bounds,
            float(config["phi_tolerance"]),
        )
        comparison.append(
            {
                "allocation": allocation,
                "phi": phi,
                "length_loss_one_by_one": loss0,
                "length_loss_fitted_phi": problem.length_loss(with_phi(params, "pepsin", phi)),
            }
        )
    phi = comparison[0]["phi"]
    params = with_phi(base, "pepsin", phi)
    stages = tuple(
        replace(
            s,
            status="fitted",
            source=f"phi fitted on vreeke2023-pepsin {', '.join(on)} (length loss)",
        )
        for s in params.plans["pepsin"]
    )
    params = replace(params, plans={**params.plans, "pepsin": stages})
    sites, units, peptides = problem.counts()
    return FitResult(
        name="pepsin",
        params=params,
        values={"phi": phi},
        start={"phi": 0.0},
        loss={
            "length_start": problem.length_loss(base),
            "length_end": problem.length_loss(params),
            "site_start": problem.site_loss(base),
            "site_end": problem.site_loss(params),
        },
        free_parameters=1,
        observed_sites=sites,
        observed_site_units=units,
        observed_peptides=peptides,
        notes=[
            "allocation: alpha-lactalbumin is one chain, so shared and per-chain give the same "
            "digest (the comparison rows agree); not fitted"
        ],
        comparison=comparison,
    )


def _with_settings(
    build: Callable[[dict[str, float], str, float], EngineParams],
    allocation: str,
    phi: float,
    values: dict[str, float],
) -> EngineParams:
    return build(values, allocation, phi)


def fit_blp(
    samples: Mapping[str, Observed],
    evaluations: Mapping[str, gate3.Evaluation],
    on: list[str] | None = None,
) -> FitResult:
    """BLP factors, phi and allocation; `on` overrides the fit evaluations of the config."""
    config = gate3.load_config()["fits"]
    spec = config["blp"]
    on = on or list(spec["evaluations"])
    problem = Problem(_samples(samples, evaluations, on, None))
    base = parameters.preset("phase3")
    model = SiteModel(mode="rule", status="fitted")
    blocks = [Block("P1", "P1", "D"), Block("P1'", "P1'", specificity.RESIDUES)]
    bounds = (float(config["phi_bounds"][0]), float(config["phi_bounds"][1]))
    source = f"fitted on butre2014 {', '.join(on)} (site loss)"

    def build(values: dict[str, float], allocation: str, phi: float) -> EngineParams:
        params = with_factors(base, "S01.271", model, factor_tables(values), source)
        return with_phi(with_allocation(params, "blp", allocation), "blp", phi)

    def length_at(values: dict[str, float], allocation: str, phi: float) -> float:
        return problem.length_loss(build(values, allocation, phi))

    start = {f"{b.position}:{r}": 1.0 for b in blocks for r in b.residues}
    # 1. allocation and phi on the starting factors
    comparison = []
    for allocation in config["allocation_choices"]:
        loss0 = problem.length_loss(build(start, allocation, 0.0))
        phi = fit_phi(
            functools.partial(length_at, start, allocation),
            bounds,
            float(config["phi_tolerance"]),
        )
        comparison.append(
            {
                "step": "starting factors",
                "allocation": allocation,
                "phi": phi,
                "length_loss_one_by_one": loss0,
                "length_loss_fitted_phi": problem.length_loss(build(start, allocation, phi)),
                "site_loss_fitted_phi": problem.site_loss(build(start, allocation, phi)),
            }
        )
    best = min(comparison, key=lambda r: r["length_loss_fitted_phi"])
    allocation, phi = str(best["allocation"]), float(best["phi"])
    values = dict(start)
    losses: dict[str, float] = {"site_start": problem.site_loss(build(start, "shared", 0.0))}
    losses["length_start"] = problem.length_loss(build(start, "shared", 0.0))
    for round_ in (1, 2):
        values, total, site = fit_blocks(
            problem,
            functools.partial(_with_settings, build, allocation, phi),
            blocks,
            values,
            share=False,
            config=config,
        )
        losses[f"site_round{round_}"] = site
        losses[f"objective_round{round_}"] = total
        if round_ == 1:
            phi = fit_phi(
                functools.partial(length_at, values, allocation),
                bounds,
                float(config["phi_tolerance"]),
            )
            losses["length_round1"] = problem.length_loss(build(values, allocation, phi))
    for alloc in config["allocation_choices"]:
        for label, p in (("one-by-one", 0.0), ("fitted phi", phi)):
            params = build(values, alloc, p)
            comparison.append(
                {
                    "step": "fitted factors",
                    "allocation": alloc,
                    "phi": p,
                    "mechanism": label,
                    "length_loss": problem.length_loss(params),
                    "site_loss": problem.site_loss(params),
                }
            )
    params = build(values, allocation, phi)
    losses["length_end"] = problem.length_loss(params)
    losses["site_end"] = problem.site_loss(params)
    sites, units, peptides = problem.counts()
    moved = {k: v for k, v in values.items() if abs(math.log(v)) > 1e-3}
    return FitResult(
        name="blp",
        params=params,
        values={**moved, "phi": phi, "allocation_shared": float(allocation == "shared")},
        start={"phi": 0.0, "factors": 1.0},
        loss=losses,
        free_parameters=1 + len(blocks[0].residues) + len(blocks[1].residues) + 1,
        observed_sites=sites,
        observed_site_units=units,
        observed_peptides=peptides,
        notes=[f"allocation chosen: {allocation}", f"phi {phi:.4f}"],
        comparison=comparison,
    )


def _potato_blocks(enzyme: str) -> tuple[list[Block], list[Block]]:
    if enzyme == "neutrase":
        return (
            [Block("P1'", "P1'", RULE_RESIDUES["bacillolysin-P1'"])],
            [Block("P1", "P1", specificity.RESIDUES), Block("P2'", "P2'", specificity.RESIDUES)],
        )
    return [Block("P1", "P1", RULE_RESIDUES["subtilisin-P1"])], []


def fit_potato(
    name: str,
    samples: Mapping[str, Observed],
    evaluations: Mapping[str, gate3.Evaluation],
    blp: FitResult | None,
    *,
    all_classes: bool = False,
) -> FitResult:
    """Neutrase or Alcalase factors (and Alcalase's shares) on one class split of potato,
    or on every class with all_classes."""
    config = gate3.load_config()["fits"]
    spec = config[name]
    enzyme = name.split("-", maxsplit=1)[0]
    classes = None if all_classes else spec["classes"]
    problem = Problem(_samples(samples, evaluations, list(spec["evaluations"]), classes))
    base = parameters.preset("phase3")
    fitted_on = ", ".join(s.sample_id for s in problem.samples)
    source = f"fitted on pxd034139 {fitted_on}, classes '{classes or 'all'}' (site loss)"
    if enzyme == "neutrase":
        key = "neutrase/bacillolysin"
        model = base.models["M04.014"]
        assert isinstance(model, SiteModel)
    else:
        key = "alcalase/subtilisin Carlsberg"
        model = SiteModel(mode="rule")
        if blp is None:
            raise ValueError("the Alcalase fits need the BLP fit")
        base = replace(base, models={**base.models, "S01.271": blp.params.models["S01.271"]})
    share = enzyme == "alcalase"

    def build(values: dict[str, float]) -> EngineParams:
        params = with_factors(base, key, model, factor_tables(values), source)
        if share:
            params = with_glu_share(params, values.get("share", 0.1), source)
        return params

    blocks, optional = _potato_blocks(enzyme)
    start: dict[str, float] = {f"{b.position}:{r}": 1.0 for b in blocks for r in b.residues}
    if share:
        start["share"] = 0.1
    losses = {"site_start": problem.site_loss(build(start))}
    values, total, site = fit_blocks(problem, build, blocks, start, share=share, config=config)
    losses["site_core"] = site
    losses["objective_core"] = total
    kept = list(blocks)
    notes = []
    for block in optional:
        trial_blocks = [*kept, block]
        trial_start = {**values, **{f"{block.position}:{r}": 1.0 for r in block.residues}}
        trial, trial_total, trial_site = fit_blocks(
            problem, build, trial_blocks, trial_start, share=share, config=config
        )
        gain = total - trial_total
        warranted = gain >= float(config["warranted_gain"])
        notes.append(
            f"block {block.name}: objective {total:.4f} -> {trial_total:.4f} "
            f"(gain {gain:.4f}; {'kept' if warranted else 'not warranted'})"
        )
        losses[f"site_with_{block.name}"] = trial_site
        if warranted:
            kept, values, total, site = trial_blocks, trial, trial_total, trial_site
    params = build(values)
    losses["site_end"] = problem.site_loss(params)
    sites, units, peptides = problem.counts()
    free = sum(len(b.residues) for b in kept) + int(share)
    moved = {k: v for k, v in values.items() if k == "share" or abs(math.log(v)) > 1e-3}
    return FitResult(
        name=name,
        params=params,
        values=moved,
        start={"share": 0.1} if share else {"factors": 1.0},
        loss=losses,
        free_parameters=free,
        observed_sites=sites,
        observed_site_units=units,
        observed_peptides=peptides,
        notes=notes,
    )


FITS = (
    "pepsin",
    "blp",
    "neutrase-fit-patatin",
    "neutrase-fit-rest",
    "alcalase-fit-patatin",
    "alcalase-fit-rest",
)


def fit_all(samples: Mapping[str, Observed]) -> dict[str, FitResult]:
    """Every fit of configs/gate3.toml on its own fit data, in dependency order."""
    evaluations = {e.id: e for e in gate3.expand(gate3.load_config()["evaluations"], samples)}
    out = {"pepsin": fit_pepsin(samples, evaluations), "blp": fit_blp(samples, evaluations)}
    for name in FITS[2:]:
        out[name] = fit_potato(name, samples, evaluations, out["blp"])
    return out


REFIT_DATA = {
    "pepsin": ["pepsin-ph1", "pepsin-ph2", "pepsin-ph3"],
    "blp": ["blp-ph7", "blp-ph8", "blp-ph9"],
}


def refit_all(samples: Mapping[str, Observed]) -> dict[str, FitResult]:
    """The same fits on all calibration data: pepsin pH 1-3, Butre 1% WPI pH 7-9, every
    potato class; the source of the fitted preset in configs/engine.toml."""
    evaluations = {e.id: e for e in gate3.expand(gate3.load_config()["evaluations"], samples)}
    out = {
        "pepsin": fit_pepsin(samples, evaluations, REFIT_DATA["pepsin"]),
        "blp": fit_blp(samples, evaluations, REFIT_DATA["blp"]),
    }
    for name in ("neutrase-fit-patatin", "alcalase-fit-patatin"):
        enzyme = name.split("-", maxsplit=1)[0]
        fit = fit_potato(name, samples, evaluations, out["blp"], all_classes=True)
        fit.name = enzyme
        out[enzyme] = fit
    return out


def fitted_params(fits: Mapping[str, FitResult]) -> dict[str, EngineParams]:
    """The params each evaluation names: unfitted presets plus the fits."""
    out = gate3.unfitted_params()
    for name, fit in fits.items():
        out[name] = fit.params
    return out
