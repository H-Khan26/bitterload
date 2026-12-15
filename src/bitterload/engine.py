"""Phase 3 digestion engine: weighted sites, first-order kinetics, phi, stages and an exo pass.

Every bond b of a chain has a weight w_b per endo stage (specificity.bond_weights, combined over
the stage's components). Cutting is first order per site: after exposure t a site is cut with
p_b = 1 - exp(-t w_b), independently of the others. The exposure is solved so that the bonds cut
match the stage's share of the DH budget, either per chain (each chain reaches the target alone,
as in Phase 1) or shared (one t for the whole mixture, so site-rich chains are cut more).

Components of one endo stage combine in one of two ways. Without activity shares a site weighs
the largest component weight (the Phase 1 union: with 0/1 rules every site weighs 1). With
shares, w_b = sum_c share_c w_cb / mean_c / sum of the shares, where mean_c is component c's
weight per bond averaged over every bond of the mixture's digested (non-native) chains, each
chain weighted by its abundance in umol/g. share_c is thus component c's share of the initial
cutting rate on the whole mixture. It is not the rate share on any single chain (a chain poor in
c's sites is cut mostly by the others), so under per-chain allocation, where each chain is solved
alone, a share sets no chain's rate split, and the same share means different things on
different substrates. A component with no site anywhere on the substrate (mean_c = 0) is
dropped, the remaining shares are renormalised, and the stage diagnostics name it in
dropped_components.

Mechanism factor phi: in each endo stage a share phi of the molecules escapes the stage and the
rest is cut harder, so the stage still reaches its share of the DH. Assumed: the escape is
decided independently in each stage for whole original chain molecules, so a molecule cut in
stage 1 can still escape stage 2 (its fragments then all escape together). Molecules thus fall
into classes by which stages attacked them; within a class the sites stay independent with
p_b = 1 - prod over attacking stages of (1 - p_kb). Fragment yields are exact per class
(yield = p_i p_j prod(1 - p_k) over interior sites; one p factor for a terminal fragment) and the
peptidome is their mixture. phi = 0 is one-by-one; DigestSpec.mechanism must say "zipper"
exactly when some stage has phi > 0.

Sequential stages: endo stages compose through the classes above (an enzyme added partway
through), then exo stages trim the resulting population (ladder.py, closed form). Assumed: exo
stages trim every molecule, including chains that escaped every endo stage intact. The DH
budget is split by each stage's dh_share; exo cuts count toward the DH because each frees an
amino group. Endo stages after exo stages are not supported. complete=True (the complete null)
cuts every endo site and drops the exo stages and phi.

What plays the role of p > 1: a stage's target is reachable only up to its capacity, the cuts at
infinite exposure (every remaining site, or every ladder run to its stop). p_raw = target /
capacity; above 1 the stage is saturated, simulated at infinite exposure, and the DH reached
falls short. Under weights p_raw_effective = target / (capacity x S_eff / S), with S_eff the
Kish effective number of sites, is a heuristic flag for a DH that only minor sites can supply;
it is not a probability, and values above 1 do not mean the DH is out of reach.

With the "phase1" preset (rule weights, per-chain, phi = 0, no exo) every chain takes the closed
form p = site_probability(...) and ruledigest.expected_chain, so the output equals RuleDigester.
Monte Carlo ("monte-carlo") samples molecules with the solved exposures; it exists to check the
closed forms and for the length-matched null (nulls.py).
"""

from __future__ import annotations

import functools
import itertools
import math
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize

from bitterload import chem, cleavage, enzymes, ladder, mixture, parameters, schema, specificity
from bitterload.digest import MECHANISMS, DigestSpec, cleaved_bond_fraction, site_probability
from bitterload.enzymes import Component, Preparation
from bitterload.parameters import EngineParams, Stage
from bitterload.ruledigest import Digest, chain_rng, digest_chain, expected_chain
from bitterload.specificity import LadderModel, SiteModel
from bitterload.substrate import Chain

METHODS = ("expected", "monte-carlo")
MAX_DOUBLINGS = 200  # bracket search for an exposure
Spans = dict[tuple[int, int], float]
# Per chain: aminopeptidase and dipeptidyl step rates with the exposure folded in, whether
# dipeptides split, and whether the exposure is infinite.
ExoPlan = dict[str, tuple[np.ndarray, np.ndarray, bool, bool]]


@dataclass
class ResolvedStage:
    index: int
    stage: Stage
    source: Preparation
    components: tuple[Component, ...]
    allocation: str
    phi: float = 0.0
    dropped: tuple[str, ...] = ()  # endo components with no site anywhere on the substrate


@dataclass
class ChainWork:
    chain: Chain
    umol: float
    bonds: int
    target: float  # bond fraction for the whole DH budget
    weights: list[np.ndarray] = field(default_factory=list)  # per endo stage
    sites: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    classes: list[tuple[float, tuple[bool, ...]]] = field(default_factory=list)
    survival: list[np.ndarray] = field(default_factory=list)  # per class, per bond
    stage_p: list[np.ndarray] = field(default_factory=list)  # per endo stage, per bond
    uniform_p: float | None = None  # set when the Phase 1 closed form applies
    endo_cuts: float = 0.0
    exo_cuts: float = 0.0
    saturated: bool = False
    rows: list[dict[str, object]] = field(default_factory=list)  # stage diagnostics

    @property
    def active(self) -> bool:
        return not self.chain.native_peptide and self.bonds > 0


@dataclass
class Solved:
    stages: list[ResolvedStage]
    work: list[ChainWork]
    populations: dict[str, Spans]  # chain id -> expected copies of each span per molecule
    exo_plans: list[ExoPlan]
    ignored: str | None


def solve_exposure(multiplier: np.ndarray, weight: np.ndarray, target: float) -> float:
    """t with sum m (1 - exp(-t w)) = target; inf at or beyond the capacity sum m (w > 0)."""
    live = (weight > 0) & (multiplier > 0)
    m, w = multiplier[live], weight[live]
    if target <= 0 or not len(w):
        return 0.0 if target <= 0 else math.inf
    if target >= m.sum():
        return math.inf

    def gap(t: float) -> float:
        return float((m * -np.expm1(-t * w)).sum()) - target

    high = 1.0 / float(w.mean())
    for _ in range(MAX_DOUBLINGS):
        if gap(high) >= 0:
            break
        high *= 2.0
    else:
        raise ValueError(f"no exposure reaches {target} cuts below {high:g}")
    return float(optimize.brentq(gap, 0.0, high, xtol=1e-300, rtol=1e-15, maxiter=500))


def cut_probability(weight: np.ndarray, t: float) -> np.ndarray:
    if math.isinf(t):
        return (weight > 0).astype(float)
    return -np.expm1(-t * weight)


def expected_spans(length: int, sites: list[int], p: np.ndarray) -> Spans:
    """Exact expected copies of each fragment span per molecule, sites cut independently."""
    p = np.asarray(p, dtype=float)
    if not len(sites) or np.all(p == p[0]):
        return expected_chain(length, sites, float(p[0]) if len(p) else 0.0).spans
    bounds = np.asarray([-1, *sites, length - 1])
    last = len(bounds) - 1
    edge = np.concatenate([[1.0], p, [1.0]])
    keep = 1.0 - p
    spans: Spans = {}
    for i in range(last):
        interior = np.concatenate([[1.0], np.cumprod(keep[i:])])
        yields = edge[i] * edge[i + 1 : last + 1] * interior
        start = int(bounds[i]) + 1
        for end, value in zip((bounds[i + 1 :] + 1).tolist(), yields.tolist(), strict=True):
            if value > 0.0:
                spans[(start, end)] = value
    return spans


def combine_weights(
    per_component: list[np.ndarray], shares: list[float] | None, means: list[float]
) -> np.ndarray:
    if shares is None:
        return per_component[0] if len(per_component) == 1 else np.maximum.reduce(per_component)
    total = sum(share for share, mean in zip(shares, means, strict=True) if mean > 0)
    weight = np.zeros_like(per_component[0])
    for w, share, mean in zip(per_component, shares, means, strict=True):
        if mean > 0 and share > 0:
            weight += share / total * w / mean
    return weight


@dataclass(frozen=True)
class Engine:
    """Digester for schema.PEPTIDOME with the Phase 3 parameter surface.

    shares are mass shares per parent protein (mixture.py); params the fit surface
    (parameters.EngineParams); method "expected" (exact) or "monte-carlo"; complete cuts every
    endo site of every non-native chain whatever the DH (no exo stage). retile (Monte Carlo
    only) puts each sampled molecule's pieces back in random order along the chain: the
    length-matched null (nulls.py).
    """

    params: EngineParams = field(default_factory=EngineParams)
    shares: Mapping[str, float] | None = None
    method: str = "expected"
    complete: bool = False
    retile: bool = False

    def digest(
        self, spec: DigestSpec, chains: list[Chain], preparation: Preparation
    ) -> pd.DataFrame:
        return self.run(spec, chains, preparation).peptidome

    def describe(self) -> dict[str, object]:
        return {
            "engine": "engine",
            "params": self.params.to_dict(),
            "shares": None if self.shares is None else dict(self.shares),
            "method": self.method,
            "complete": self.complete,
            "retile": self.retile,
        }

    # -- plan -------------------------------------------------------------------------------

    def _stages(self, spec: DigestSpec, preparation: Preparation) -> list[ResolvedStage]:
        preparations = {**enzymes.load(), preparation.key: preparation}
        plan = self.params.plan(preparation.key)
        found = parameters.plan_problems(
            f"plan for {preparation.key}", preparation.key, plan, preparations, self.params
        )
        if found:
            raise ValueError("; ".join(found))
        resolved = []
        for index, stage in enumerate(plan):
            source = preparations[stage.preparation or preparation.key]
            if not source.simulable:
                raise ValueError(f"{source.key} (class {source.model_class}) is not simulable")
            phi = (
                self.params.intact_fraction
                if stage.intact_fraction is None
                else stage.intact_fraction
            )
            resolved.append(
                ResolvedStage(
                    index=index,
                    stage=stage,
                    source=source,
                    components=parameters.stage_components(stage, source),
                    allocation=stage.allocation or self.params.allocation,
                    phi=phi if stage.kind == "endo" else 0.0,
                )
            )
        if self.complete:
            resolved = [r for r in resolved if r.stage.kind == "endo"]
            for r in resolved:
                r.phi = 0.0
        if not any(r.stage.kind == "endo" for r in resolved):
            raise ValueError(f"{preparation.key} has no endopeptidase component")
        zipper = any(r.phi > 0 for r in resolved)
        if spec.mechanism not in MECHANISMS:
            raise ValueError(f"mechanism '{spec.mechanism}' is not one of {MECHANISMS}")
        if zipper != (spec.mechanism == "zipper"):
            raise ValueError(
                f"mechanism '{spec.mechanism}' disagrees with intact_fraction "
                f"{[r.phi for r in resolved]}: 'zipper' needs some phi > 0, 'one-by-one' none"
            )
        return resolved

    # -- run --------------------------------------------------------------------------------

    def solve(self, spec: DigestSpec, chains: list[Chain], preparation: Preparation) -> Solved:
        """Every exposure solved and the exact positional populations, before any sampling."""
        if self.method not in METHODS:
            raise ValueError(f"method '{self.method}' is not one of {METHODS}")
        if self.method == "monte-carlo" and spec.replicates < 1:
            raise ValueError("replicates must be at least 1")
        if self.retile and self.method != "monte-carlo":
            raise ValueError("retile needs method 'monte-carlo'")
        if not preparation.simulable:
            raise ValueError(
                f"{preparation.key} (class {preparation.model_class}) is not simulable"
            )
        found = parameters.problems(self.params, {**enzymes.load(), preparation.key: preparation})
        if found:
            raise ValueError("; ".join(found))
        stages = self._stages(spec, preparation)
        used = {c.name for r in stages if r.source.key == preparation.key for c in r.components}
        ignored = "; ".join(c.name for c in preparation.components if c.name not in used) or None

        work = self._prepare(spec, chains, stages)
        endo = [r for r in stages if r.stage.kind == "endo"]
        exo = [r for r in stages if r.stage.kind == "exo"]
        self._solve_endo(work, endo)
        populations = {w.chain.chain_id: self._endo_population(w) for w in work if w.active}
        exo_plans = self._solve_exo(work, exo, populations)
        return Solved(stages, work, populations, exo_plans, ignored)

    def run(self, spec: DigestSpec, chains: list[Chain], preparation: Preparation) -> Digest:
        solved = self.solve(spec, chains, preparation)
        populations = solved.populations
        sampled: dict[str, float] | None = None
        if self.method == "monte-carlo":
            sampled = {}
            for w in solved.work:
                if w.active:
                    populations[w.chain.chain_id], sampled[w.chain.chain_id] = self.sample_chain(
                        w,
                        solved.exo_plans,
                        spec.replicates,
                        chain_rng(spec.seed, w.chain.chain_id),
                    )
        return self._assemble(
            spec, solved.work, populations, solved.ignored, solved.stages, sampled
        )

    def _prepare(
        self, spec: DigestSpec, chains: list[Chain], stages: list[ResolvedStage]
    ) -> list[ChainWork]:
        abundance = mixture.chain_umol_per_g(
            chains, self.shares if self.shares is not None else mixture.equal_shares(chains)
        )
        work = []
        for chain in chains:
            bonds = chain.length - 1
            target = (
                cleaved_bond_fraction(
                    spec.dh_percent, spec.h_tot_reported, chem.bonds_per_gram(chain.sequence)
                )
                if bonds
                else 0.0
            )
            work.append(ChainWork(chain, abundance[chain.chain_id], bonds, target))
        endo = [r for r in stages if r.stage.kind == "endo"]
        for r in endo:
            per_chain = {
                w.chain.chain_id: [
                    specificity.bond_weights(
                        w.chain.sequence,
                        c,
                        _site_model(self.params, r.source.key, c),
                        self.params.matrices,
                    )
                    for c in r.components
                ]
                for w in work
            }
            shares = (
                None
                if r.stage.shares is None
                else [float(r.stage.shares[c.name]) for c in r.components]
            )
            # Abundance-weighted mean weight per bond over the mixture's digested chains.
            active = [w for w in work if w.active]
            total_bonds = sum(w.umol * w.bonds for w in active)
            means = [
                sum(w.umol * float(per_chain[w.chain.chain_id][i].sum()) for w in active)
                / total_bonds
                if total_bonds
                else 0.0
                for i in range(len(r.components))
            ]
            r.dropped = tuple(
                c.name for c, mean in zip(r.components, means, strict=True) if mean <= 0
            )
            for w in work:
                w.weights.append(combine_weights(per_chain[w.chain.chain_id], shares, means))
        for w in work:
            support = np.zeros(max(w.bonds, 0), dtype=bool)
            for weight in w.weights:
                support |= weight > 0
            w.sites = np.flatnonzero(support)
            phis = [r.phi for r in endo]
            options = [(True,) if phi == 0 else (True, False) for phi in phis]
            for attacked in itertools.product(*options):
                prob = 1.0
                for hit, phi in zip(attacked, phis, strict=True):
                    prob *= (1.0 - phi) if hit else phi
                w.classes.append((prob, attacked))
            w.survival = [np.ones(max(w.bonds, 0)) for _ in w.classes]
        return work

    # -- endo -------------------------------------------------------------------------------

    def _solve_endo(self, work: list[ChainWork], endo: list[ResolvedStage]) -> None:
        for k, r in enumerate(endo):
            share = r.stage.dh_share
            active = [w for w in work if w.active]
            exposures: dict[str, float] = {}
            fast: dict[str, float] = {}
            for w in active:
                weight = w.weights[k]
                on = weight[weight > 0]
                uniform = k == 0 and (not len(on) or bool(np.all(on == on[0])))
                if self.complete or (r.allocation == "per-chain" and uniform):
                    p_raw = site_probability(w.target * share, w.bonds, len(on)) / (1.0 - r.phi)
                    fast[w.chain.chain_id] = 1.0 if self.complete else min(p_raw, 1.0)
            if r.allocation == "shared" and not self.complete:
                m = np.concatenate([w.umol * self._multiplier(w, k) for w in active])
                weights = np.concatenate([w.weights[k] for w in active])
                total = sum(w.umol * w.target * share * w.bonds for w in active)
                t = solve_exposure(m, weights, total)
                exposures = {w.chain.chain_id: t for w in active}
                capacity = float(m[weights > 0].sum())
                mixture_saturated = total > capacity
            else:
                mixture_saturated = False
                for w in active:
                    if w.chain.chain_id in fast:
                        p = fast[w.chain.chain_id]
                        on = w.weights[k][w.weights[k] > 0]
                        exposures[w.chain.chain_id] = (
                            math.inf if p >= 1.0 else -math.log1p(-p) / float(on[0])
                        )
                    else:
                        exposures[w.chain.chain_id] = solve_exposure(
                            self._multiplier(w, k), w.weights[k], w.target * share * w.bonds
                        )
            for w in active:
                self._apply_endo(w, k, r, exposures[w.chain.chain_id], fast, mixture_saturated)

    @staticmethod
    def _multiplier(w: ChainWork, k: int) -> np.ndarray:
        """Per bond, the share of molecules attacked in stage k on which the bond is still whole."""
        m = np.zeros(w.bonds)
        for (prob, attacked), survival in zip(w.classes, w.survival, strict=True):
            if attacked[k]:
                m += prob * survival
        return m

    def _apply_endo(
        self,
        w: ChainWork,
        k: int,
        r: ResolvedStage,
        t: float,
        fast: Mapping[str, float],
        mixture_saturated: bool,
    ) -> None:
        weight = w.weights[k]
        on = weight > 0
        m = self._multiplier(w, k)
        target = w.target * r.stage.dh_share * w.bonds
        capacity = float(m[on].sum())
        if w.chain.chain_id in fast:
            p_value = fast[w.chain.chain_id]
            p = np.where(on, p_value, 0.0)
            p_raw = site_probability(w.target * r.stage.dh_share, w.bonds, int(on.sum())) / (
                1.0 - r.phi
            )
            if len(w.classes) == 1 and len(w.weights) == 1:
                w.uniform_p = p_value
        else:
            p = cut_probability(weight, t)
            p_raw = target / capacity if capacity > 0 else math.inf
        w.stage_p.append(p)
        new_cuts = float((m * p).sum())
        for index, (_, attacked) in enumerate(w.classes):
            if attacked[k]:
                w.survival[index] = w.survival[index] * (1.0 - p)
        saturated = (p_raw > 1.0 if r.allocation == "per-chain" else mixture_saturated) and not (
            self.complete
        )
        w.saturated |= saturated
        w.endo_cuts += new_cuts
        on_weights = weight[on]
        effective = float(on_weights.sum() ** 2 / (on_weights**2).sum()) if len(on_weights) else 0.0
        w.rows.append(
            {
                "stage": r.index,
                "kind": "endo",
                "preparation": r.source.key,
                "components": "; ".join(c.name for c in r.components),
                "allocation": r.allocation,
                "chain_id": w.chain.chain_id,
                "dropped_components": "; ".join(r.dropped) or None,
                "status": "complete" if self.complete else "saturated" if saturated else "cut",
                "dh_share": r.stage.dh_share,
                "intact_fraction": r.phi,
                "exposure": t,
                "sites": int(on.sum()),
                "sites_effective": effective,
                "bond_fraction_target": target / w.bonds,
                "p_raw": p_raw,
                "p_raw_effective": (
                    target / (capacity * effective / on.sum()) if capacity > 0 else math.inf
                ),
                "bond_fraction_reached": new_cuts / w.bonds,
            }
        )

    def _endo_population(self, w: ChainWork) -> Spans:
        sites = w.sites.tolist()
        if w.uniform_p is not None:
            return expected_chain(w.chain.length, sites, w.uniform_p).spans
        if len(w.classes) == 1:
            return expected_spans(w.chain.length, sites, (1.0 - w.survival[0])[w.sites])
        spans: Spans = {}
        for (prob, _), survival in zip(w.classes, w.survival, strict=True):
            if prob <= 0:
                continue
            for span, value in expected_spans(
                w.chain.length, sites, (1.0 - survival)[w.sites]
            ).items():
                spans[span] = spans.get(span, 0.0) + prob * value
        return spans

    def site_cuts(self, w: ChainWork) -> np.ndarray:
        """Expected endo cuts per molecule at every bond of a chain."""
        cuts = np.zeros(w.bonds)
        for (prob, _), survival in zip(w.classes, w.survival, strict=True):
            cuts += prob * (1.0 - survival)
        if w.uniform_p is not None:
            cuts = np.where(np.isin(np.arange(w.bonds), w.sites), w.uniform_p, 0.0)
        return cuts

    # -- exo --------------------------------------------------------------------------------

    def _rates(self, w: ChainWork, r: ResolvedStage) -> tuple[np.ndarray, np.ndarray]:
        amino = np.zeros(w.chain.length)
        dipeptidyl = np.zeros(w.chain.length)
        for component in r.components:
            model = self.params.model(r.source.key, component)
            if not isinstance(model, LadderModel):
                raise ValueError(f"{component.name} needs a ladder model")
            a, d = specificity.ladder_rates(w.chain.sequence, component, model)
            amino += a
            dipeptidyl += d
        return amino, dipeptidyl

    def _ladder(
        self, rates: tuple[np.ndarray, np.ndarray], starts: np.ndarray, tau: float
    ) -> ladder.Occupancy:
        a, d = rates
        unique = np.unique(starts)
        if math.isinf(tau):
            return ladder.limit(a, d, unique)
        return ladder.occupancy(a * tau, d * tau, unique)

    def _solve_exo(
        self, work: list[ChainWork], exo: list[ResolvedStage], populations: dict[str, Spans]
    ) -> list[ExoPlan]:
        """Solve each exo stage's exposure and replace the populations with its products.

        Returns per stage and chain the step rates with the exposure folded in, for sampling.
        """
        plans: list[ExoPlan] = []
        active = [w for w in work if w.active]
        for r in exo:
            split = r.stage.split_dipeptides
            rates = {w.chain.chain_id: self._rates(w, r) for w in active}
            if split and any(np.any((a > 0) & (d > 0)) for a, d in rates.values()):
                raise ValueError(
                    "split_dipeptides needs the aminopeptidase and dipeptidyl rates never both "
                    "nonzero at one position (ladder.py closed form)"
                )
            arrays = {w.chain.chain_id: _arrays(populations[w.chain.chain_id]) for w in active}

            def stage_cuts(cid: str, tau: float) -> float:
                starts, ends, copies = arrays[cid]  # noqa: B023
                if not len(starts):
                    return 0.0
                occ = self._ladder(rates[cid], starts, tau)  # noqa: B023
                return float((copies * ladder.cuts(occ, starts, ends, split)).sum())  # noqa: B023

            ids = [w.chain.chain_id for w in active]
            umol = {w.chain.chain_id: w.umol for w in active}
            targets = {w.chain.chain_id: w.target * r.stage.dh_share * w.bonds for w in active}
            capacity = {cid: stage_cuts(cid, math.inf) for cid in ids}
            top = {cid: float((rates[cid][0] + rates[cid][1]).max(initial=0.0)) for cid in ids}
            exposures: dict[str, float] = {}
            saturated: dict[str, bool] = {}
            if r.allocation == "shared":
                total = sum(umol[c] * targets[c] for c in ids)
                cap = sum(umol[c] * capacity[c] for c in ids)
                tau = _solve_monotone(
                    lambda t: sum(umol[c] * stage_cuts(c, t) for c in ids),  # noqa: B023
                    total,
                    cap,
                    max(top.values(), default=0.0),
                )
                exposures = dict.fromkeys(ids, tau)
                saturated = dict.fromkeys(ids, total > cap)
            else:
                for cid in ids:
                    exposures[cid] = _solve_monotone(
                        functools.partial(stage_cuts, cid), targets[cid], capacity[cid], top[cid]
                    )
                    saturated[cid] = targets[cid] > capacity[cid]
            plan: ExoPlan = {}
            for w in active:
                cid = w.chain.chain_id
                tau = exposures[cid]
                a, d = rates[cid]
                starts, ends, copies = arrays[cid]
                occ = self._ladder(rates[cid], starts, tau)
                made = float((copies * ladder.cuts(occ, starts, ends, split)).sum())
                populations[cid] = _spans(*ladder.products(occ, starts, ends, copies, split))
                w.saturated |= saturated[cid]
                w.exo_cuts += made
                scale = 1.0 if math.isinf(tau) else tau
                plan[cid] = (a * scale, d * scale, split, math.isinf(tau))
                w.rows.append(
                    {
                        "stage": r.index,
                        "kind": "exo",
                        "preparation": r.source.key,
                        "components": "; ".join(c.name for c in r.components),
                        "allocation": r.allocation,
                        "chain_id": cid,
                        "dropped_components": None,
                        "status": "saturated" if saturated[cid] else "cut",
                        "dh_share": r.stage.dh_share,
                        "intact_fraction": float("nan"),
                        "exposure": tau,
                        "sites": int(((a + d) > 0).sum()),
                        "sites_effective": float("nan"),
                        "bond_fraction_target": targets[cid] / w.bonds,
                        "p_raw": targets[cid] / capacity[cid] if capacity[cid] > 0 else math.inf,
                        "p_raw_effective": float("nan"),
                        "bond_fraction_reached": made / w.bonds,
                    }
                )
            plans.append(plan)
        return plans

    # -- Monte Carlo ------------------------------------------------------------------------

    def molecules(
        self, w: ChainWork, exo_plans: list[ExoPlan], replicates: int, rng: np.random.Generator
    ) -> Iterator[tuple[list[tuple[int, int]], int]]:
        """Sampled molecules of one chain: the spans each breaks into and its cut count.

        Each endo stage attacks a molecule with probability 1 - phi and then cuts each still
        whole bond with that stage's p; each exo stage then trims every piece (ladder.sample).
        """
        cut = np.zeros((replicates, w.bonds), dtype=bool)
        for k, p in enumerate(w.stage_p):
            draws = rng.random((replicates, w.bonds)) < p
            phi = 1.0 - sum(prob for prob, attacked in w.classes if attacked[k])
            if phi > 0:
                draws &= (rng.random(replicates) >= phi)[:, None]
            cut |= draws
        for row in cut:
            pieces = cleavage.spans(w.chain.length, np.flatnonzero(row).tolist())
            count = int(row.sum())
            for plan in exo_plans:
                a, d, split, infinite = plan[w.chain.chain_id]
                if infinite:  # run every ladder until it is blocked
                    a, d = a * 1e12, d * 1e12
                trimmed: list[tuple[int, int]] = []
                for start, end in pieces:
                    parts, n = ladder.sample(a, d, start, end, split, rng)
                    trimmed += parts
                    count += n
                pieces = trimmed
            yield pieces, count

    def sample_chain(
        self, w: ChainWork, exo_plans: list[ExoPlan], replicates: int, rng: np.random.Generator
    ) -> tuple[Spans, float]:
        """Mean copies of each span and mean cuts per molecule over sampled molecules."""
        if w.uniform_p is not None and not exo_plans and not self.retile:
            result = digest_chain(w.chain.length, w.sites.tolist(), w.uniform_p, replicates, rng)
            return result.spans, result.mean_cuts
        counts: Counter[tuple[int, int]] = Counter()
        total = 0
        for pieces, n in self.molecules(w, exo_plans, replicates, rng):
            counts.update(retiled(pieces, rng) if self.retile else pieces)
            total += n
        return {span: c / replicates for span, c in counts.items()}, total / replicates

    # -- output -----------------------------------------------------------------------------

    def _assemble(
        self,
        spec: DigestSpec,
        work: list[ChainWork],
        populations: Mapping[str, Spans],
        ignored: str | None,
        stages: list[ResolvedStage],
        sampled_cuts: Mapping[str, float] | None,
    ) -> Digest:
        floor = self.params.min_copies
        simulated: dict[str, float] = {}
        native: dict[str, float] = {}
        rows, stage_rows = [], []
        site_cuts: dict[str, np.ndarray] = {}
        endo_share = sum(r.stage.dh_share for r in stages if r.stage.kind == "endo")
        escape = math.prod(r.phi for r in stages if r.stage.kind == "endo")
        for w in work:
            chain, umol, bonds, sites = w.chain, w.umol, w.bonds, len(w.sites)
            p_raw = (
                site_probability(w.target * endo_share, bonds, sites) / (1.0 - escape)
                if bonds
                else 0.0
            )
            if chain.native_peptide:
                status, p_used, expected, reached = "native", 0.0, 0.0, 0.0
                if umol > 0:
                    native[chain.sequence] = native.get(chain.sequence, 0.0) + umol
            else:
                status = "complete" if self.complete else "saturated" if w.saturated else "cut"
                if bonds == 0:
                    population: Spans = {(0, chain.length): 1.0}
                    p_used, expected = (1.0 if self.complete else 0.0), 0.0
                else:
                    population = populations[chain.chain_id]
                    site_cuts[chain.chain_id] = self.site_cuts(w)
                    if w.uniform_p is not None:
                        p_used = w.uniform_p
                        expected = w.uniform_p * sites + w.exo_cuts
                    else:
                        p_used = w.endo_cuts / sites if sites else 0.0
                        expected = w.endo_cuts + w.exo_cuts
                reached = sampled_cuts[chain.chain_id] if sampled_cuts and bonds else expected
                for (start, end), copies in population.items():
                    if copies < floor:
                        continue
                    peptide = chain.sequence[start:end]
                    if umol > 0:
                        simulated[peptide] = simulated.get(peptide, 0.0) + copies * umol
            rows.append(
                {
                    "chain_id": chain.chain_id,
                    "accession": chain.accession,
                    "protein_class": chain.protein_class,
                    "status": status,
                    "umol_per_g_protein": umol,
                    "bonds": bonds,
                    "sites": sites,
                    "bond_fraction_target": w.target,
                    "p_raw": p_raw,
                    "p_used": p_used,
                    "bond_fraction_expected": expected / bonds if bonds else 0.0,
                    "bond_fraction_reached": reached / bonds if bonds else 0.0,
                    "ignored_components": ignored,
                }
            )
            stage_rows += w.rows

        condition = {
            "substrate": spec.substrate,
            "enzyme": spec.enzyme,
            "dh_percent": spec.dh_percent,
        }
        peptidome = pd.DataFrame(
            [
                {**condition, "peptide": peptide, "umol_per_g_protein": umol, "origin": origin}
                for origin, table in (("simulated", simulated), ("native", native))
                for peptide, umol in sorted(table.items())
            ],
            columns=[c.name for c in schema.PEPTIDOME.columns],
        )
        diagnostics = pd.DataFrame([{**condition, **row} for row in rows])
        diagnostics = diagnostics[[c.name for c in schema.DIGEST_DIAGNOSTICS.columns]]
        stage_table = pd.DataFrame(
            [{**condition, **row} for row in stage_rows],
            columns=[c.name for c in schema.STAGE_DIAGNOSTICS.columns],
        )
        return Digest(
            peptidome=schema.validate(peptidome, schema.PEPTIDOME),
            diagnostics=schema.validate(diagnostics, schema.DIGEST_DIAGNOSTICS),
            stages=schema.validate(stage_table, schema.STAGE_DIAGNOSTICS),
            site_cuts=site_cuts,
        )


def retiled(pieces: list[tuple[int, int]], rng: np.random.Generator) -> list[tuple[int, int]]:
    """The same piece lengths laid along the chain in a random order."""
    lengths = [end - start for start, end in pieces]
    order = rng.permutation(len(lengths))
    out, start = [], pieces[0][0] if pieces else 0
    for index in order.tolist():
        out.append((start, start + lengths[index]))
        start += lengths[index]
    return out


def _site_model(params: EngineParams, preparation: str, component: Component) -> SiteModel:
    model = params.model(preparation, component)
    if not isinstance(model, SiteModel):
        raise ValueError(f"{component.name} needs a site model")
    return model


def _arrays(spans: Spans) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not spans:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0)
    keys = np.array(list(spans), dtype=np.int64)
    return keys[:, 0], keys[:, 1], np.fromiter(spans.values(), dtype=float, count=len(spans))


def _spans(starts: np.ndarray, ends: np.ndarray, copies: np.ndarray) -> Spans:
    """Sum repeated spans, in order of first appearance by (start, end)."""
    if not len(starts):
        return {}
    width = int(ends.max()) + 1
    keys = starts.astype(np.int64) * width + ends.astype(np.int64)
    unique, inverse = np.unique(keys, return_inverse=True)
    total = np.bincount(inverse, weights=copies, minlength=len(unique))
    return {
        (int(key // width), int(key % width)): float(value)
        for key, value in zip(unique.tolist(), total.tolist(), strict=True)
        if value > 0.0
    }


def _solve_monotone(
    fun: Callable[[float], float], target: float, capacity: float, top_rate: float
) -> float:
    """Exposure at which an increasing function of exposure meets the target."""
    if target <= 0:
        return 0.0
    if target >= capacity:
        return math.inf
    high = 1.0 / top_rate if top_rate > 0 else 1.0
    for _ in range(MAX_DOUBLINGS):
        if fun(high) >= target:
            break
        high *= 2.0
    else:
        raise ValueError(f"no exposure reaches {target} exo cuts below {high:g}")
    return float(
        optimize.brentq(lambda t: fun(t) - target, 0.0, high, xtol=1e-14 * high, rtol=1e-12)
    )
