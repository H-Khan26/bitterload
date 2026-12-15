"""The threshold-predictor ladder: named (features, head) pairs and the inner selection loop.

A rung is one featuriser set with one head and the hyperparameter grid that head is allowed to
search. Selection happens in an inner cross-validation over the training rows the caller hands in,
scored by held-out Tobit log-likelihood, so a rung tuned inside an outer split never sees the
held-out studies. The caller owns the outer split; nothing here reads it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold

from bitterload import features, heads

# A held-out score: (predicted mean, recorded value, censoring flags, fitted sigma) -> higher is
# better. The evaluation can supply its own without touching the heads.
Score = Callable[[np.ndarray, np.ndarray, np.ndarray, float], float]

# The ridge penalty is alpha * ||beta||^2 against a per-row log-likelihood, so alpha scales with
# the training rows: at about 360 rows, alpha = 1 is a conventional lambda of a few hundred. A
# 960- or 1280-wide embedding interpolates its training rows for every alpha at or below 10, where
# the fitted sigma pins at SIGMA_BOUNDS and the held-out log-likelihood collapses. The grid
# therefore has to reach well past 10 or the widest rungs are judged in that degenerate regime.
RIDGE_GRID: tuple[dict[str, float], ...] = tuple(
    {"alpha": alpha} for alpha in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3, 1e4)
)
KERNEL_GRID: tuple[dict[str, float], ...] = tuple(
    {"alpha": alpha, "gamma_multiplier": multiplier}
    for alpha in (1e-3, 1e-2, 1e-1, 1.0)
    for multiplier in (0.25, 1.0, 4.0)
)


@dataclass(frozen=True)
class Rung:
    name: str
    features: tuple[str, ...]
    head: str
    grid: tuple[dict[str, float], ...]
    use_censored: bool = True

    @property
    def extras(self) -> tuple[str, ...]:
        """Optional dependency groups this rung needs installed."""
        needed = {features.get(name).extra for name in self.features} - {""}
        return tuple(sorted(needed))

    def build(self, parameters: dict[str, float]) -> Any:
        return heads.build(self.head, self.features, use_censored=self.use_censored, **parameters)


@dataclass(frozen=True)
class Selection:
    rung: str
    parameters: dict[str, float]
    score: float  # mean held-out Tobit log-likelihood per row
    table: list[dict[str, Any]] = field(default_factory=list)


def folds(
    censored: np.ndarray, *, splits: int, seed: int, groups: Sequence[str] | None = None
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Inner folds: grouped when groups are given, otherwise stratified on censoring status.

    Stratifying keeps censored rows in every fold, which matters when they are a small minority.
    With too few of one kind to stratify, the folds fall back to a plain shuffled split. Grouped
    folds come from GroupKFold, which is deterministic and ignores the seed.
    """
    index = np.arange(len(censored))
    if groups is not None:
        return list(GroupKFold(n_splits=splits).split(index, groups=np.asarray(groups)))
    flags = np.asarray(censored, dtype=int)
    smallest = min(int((flags == 0).sum()), int((flags == 1).sum()))
    if smallest >= splits:
        stratified = StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)
        return list(stratified.split(index, flags))
    plain = KFold(n_splits=splits, shuffle=True, random_state=seed)
    return list(plain.split(index))


def inner_select(
    rung: Rung,
    peptides: Sequence[str],
    log10_threshold_m: np.ndarray,
    censored: np.ndarray,
    *,
    splits: int = 5,
    seed: int = 0,
    groups: Sequence[str] | None = None,
    score: Score = heads.mean_log_likelihood,
) -> Selection:
    """Pick hyperparameters by a held-out score inside the training rows only, higher being better.

    The default score is the per-row Tobit log-likelihood, the only criterion here that uses the
    censored rows at all. It rewards a well-calibrated noise scale as much as a good mean, so an
    evaluation whose headline metric is something else should pass that metric as `score` rather
    than inherit this one.

    Every candidate is scored on all held-out rows, censored ones included, so a head fitted
    without the censored rows is still judged on them and the comparison stays fair.

    The folds split rows. A pooled label table can hold the same sequence from two studies, and a
    sequence on both sides of an inner fold leaks, so when the caller names no groups and the
    peptides repeat, the peptide itself becomes the group.
    """
    sequences = list(peptides)
    value = np.asarray(log10_threshold_m, dtype=float)
    flags = np.asarray(censored, dtype=bool)
    if groups is None and len(set(sequences)) != len(sequences):
        groups = sequences
    parts = folds(flags, splits=splits, seed=seed, groups=groups)
    table: list[dict[str, Any]] = []
    for parameters in rung.grid:
        scores = []
        failures: list[str] = []
        for train, test in parts:
            model = rung.build(parameters)
            try:
                model.fit([sequences[i] for i in train], value[train], flags[train])
                centre = model.location([sequences[i] for i in test])
            except (ValueError, np.linalg.LinAlgError) as error:
                scores.append(-np.inf)
                failures.append(f"{type(error).__name__}: {error}")
                continue
            scores.append(score(centre, value[test], flags[test], model.sigma))
        mean = float(np.mean(scores)) if np.all(np.isfinite(scores)) else -np.inf
        # A fold that could not be fitted sinks its candidate, so the count has to be visible:
        # a rung that lost every fold to the same error otherwise looks merely unpromising.
        table.append(
            {
                "rung": rung.name,
                **parameters,
                "held_out_score": mean,
                "failed_folds": len(failures),
                "first_failure": failures[0] if failures else "",
            }
        )
    best = max(table, key=lambda row: row["held_out_score"])
    if not np.isfinite(best["held_out_score"]):
        raise ValueError(
            f"{rung.name}: no candidate could be fitted on any inner fold; "
            f"first failure: {table[0]['first_failure'] or 'none recorded'}"
        )
    chosen = {key: float(best[key]) for key in rung.grid[0]}
    return Selection(
        rung=rung.name,
        parameters=chosen,
        score=float(best["held_out_score"]),
        table=table,
    )


def fit_selected(
    rung: Rung,
    peptides: Sequence[str],
    log10_threshold_m: np.ndarray,
    censored: np.ndarray,
    *,
    splits: int = 5,
    seed: int = 0,
    groups: Sequence[str] | None = None,
    score: Score = heads.mean_log_likelihood,
) -> tuple[Any, Selection]:
    """Run the inner loop, then refit the winner on every training row handed in."""
    selection = inner_select(
        rung,
        peptides,
        log10_threshold_m,
        censored,
        splits=splits,
        seed=seed,
        groups=groups,
        score=score,
    )
    model = rung.build(selection.parameters)
    model.fit(peptides, log10_threshold_m, censored)
    return model, selection


def _rung(name: str, used: tuple[str, ...], head: str = "ridge", **kwargs: Any) -> Rung:
    grid = KERNEL_GRID if head == "kernel" else RIDGE_GRID
    return Rung(name=name, features=used, head=head, grid=grid, **kwargs)


# The ladder the audit climbs. `baseline` is the bar; `baseline-no-censoring` is the same features
# and head fitted on observed rows only, which is what shows what censoring buys.
DEFAULT_LADDER: tuple[Rung, ...] = (
    _rung("baseline", ("baseline",)),
    _rung("baseline-no-censoring", ("baseline",), use_censored=False),
    _rung("qvalue", ("qvalue",)),
    _rung("composition", ("aac", "dpc")),
    _rung("physchem", ("physchem", "terminal", "position")),
    _rung("physchem-kernel", ("physchem", "terminal", "position"), head="kernel"),
    _rung("fingerprint", ("fingerprint",)),
    _rung("esm2_8m", ("esm2_8m",)),
    _rung("esm2_35m", ("esm2_35m",)),
    _rung("esm2_150m", ("esm2_150m",)),
    _rung("esm2_650m", ("esm2_650m",)),
    _rung("esm2_650m-kernel", ("esm2_650m",), head="kernel"),
    _rung("esmc_300m", ("esmc_300m",)),
    _rung("esmc_600m", ("esmc_600m",)),
)


def by_name(name: str) -> Rung:
    for rung in DEFAULT_LADDER:
        if rung.name == name:
            return rung
    raise KeyError(f"unknown rung '{name}'; known: {[r.name for r in DEFAULT_LADDER]}")


def problems() -> list[str]:
    """Ladder self-consistency, checked offline by `bitterload check`."""
    found = []
    seen: set[str] = set()
    for rung in DEFAULT_LADDER:
        if rung.name in seen:
            found.append(f"ladder.{rung.name}: duplicate rung name")
        seen.add(rung.name)
        if rung.head not in heads.HEADS:
            found.append(f"ladder.{rung.name}: unknown head '{rung.head}'")
        for name in rung.features:
            if name not in features.REGISTRY:
                found.append(f"ladder.{rung.name}: unknown featuriser '{name}'")
        if not rung.grid:
            found.append(f"ladder.{rung.name}: empty hyperparameter grid")
        elif any(set(entry) != set(rung.grid[0]) for entry in rung.grid):
            # inner_select reads the chosen values by the first entry's keys.
            found.append(f"ladder.{rung.name}: grid entries do not share their keys")
    if "baseline" not in seen:
        found.append("ladder: the baseline rung is missing")
    return found
