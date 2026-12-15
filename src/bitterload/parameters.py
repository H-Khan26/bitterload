"""Engine parameters: everything a later fit may change, as plain serialisable data.

EngineParams holds
  allocation       "per-chain" (each chain reaches the DH on its own, Phase 1) or "shared"
                   (one exposure for the whole mixture, so site-rich chains are cut more)
  intact_fraction  phi of the default plan's endo stage (0 = one-by-one)
  models           component specificity, keyed "<preparation>/<component name>", else by
                   MEROPS id; a component without one gets SiteModel() or LadderModel()
  matrices         position-specific tables the models name (configs/merops_matrices.toml)
  plans            stage lists per preparation key; without one a preparation gets a single endo
                   stage over all its endopeptidase components (exopeptidases left out)
  min_copies       spans expected fewer times per chain molecule are dropped (0 keeps all)

A Stage is one enzyme addition: kind "endo" or "exo", the preparation it comes from (None is the
preparation being digested), its components (empty = all of that kind), its share of the DH
budget, and for endo stages phi and the component activity shares (None = Phase 1 union of
sites, each site weight the largest component weight). Every block carries a status (cited,
derived, assumed, fitted) and a source.

A share is a component's share of the initial cutting rate on the whole mixture: its weights
are divided by their abundance-weighted mean over every bond of the digested chains. It is not
the rate share on any single chain, so under per-chain allocation it sets no chain's split and
the same value means different things on different substrates; a component with no site on the
substrate is dropped and the others share its part (engine.py). phi is decided independently in
each endo stage for whole original molecules (assumed; engine.py).

configs/engine.toml holds the named presets: "phase1" reproduces the Phase 1 engine exactly;
"phase3" is the cited and assumed starting point for fitting.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any

from bitterload import enzymes, paths, specificity
from bitterload.specificity import CountFactor, LadderModel, SiteModel, Table

CONFIG = paths.CONFIGS / "engine.toml"
MATRICES = paths.CONFIGS / "merops_matrices.toml"
ALLOCATIONS = ("per-chain", "shared")
KINDS = ("endo", "exo")


@dataclass(frozen=True)
class Stage:
    kind: str = "endo"
    preparation: str | None = None
    components: tuple[str, ...] = ()
    dh_share: float = 1.0
    allocation: str | None = None  # None: EngineParams.allocation
    intact_fraction: float | None = None  # endo only; None: EngineParams.intact_fraction
    shares: Mapping[str, float] | None = None  # endo only: activity share per component name
    split_dipeptides: bool = False  # exo only: whether an aminopeptidase splits a dipeptide
    status: str = "assumed"
    source: str = ""


@dataclass(frozen=True)
class EngineParams:
    allocation: str = "per-chain"
    intact_fraction: float = 0.0
    models: Mapping[str, SiteModel | LadderModel] = field(default_factory=dict)
    matrices: Mapping[str, Table] = field(default_factory=dict)
    plans: Mapping[str, tuple[Stage, ...]] = field(default_factory=dict)
    min_copies: float = 0.0
    name: str = ""

    def model(self, preparation: str, component: enzymes.Component) -> SiteModel | LadderModel:
        found = self.models.get(f"{preparation}/{component.name}") or self.models.get(
            component.merops_id
        )
        if found is None:
            return LadderModel() if component.is_exo else SiteModel()
        if component.is_exo != isinstance(found, LadderModel):
            raise ValueError(f"model for {preparation}/{component.name} has the wrong kind")
        return found

    def plan(self, preparation: str) -> tuple[Stage, ...]:
        return self.plans.get(preparation, (Stage(),))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EngineParams:
        _known(data, cls, "engine parameters")
        return cls(
            allocation=data.get("allocation", "per-chain"),
            intact_fraction=float(data.get("intact_fraction", 0.0)),
            models={k: _model(v) for k, v in data.get("models", {}).items()},
            matrices={k: _table(v) for k, v in data.get("matrices", {}).items()},
            plans={k: tuple(_stage(s) for s in v) for k, v in data.get("plans", {}).items()},
            min_copies=float(data.get("min_copies", 0.0)),
            name=data.get("name", ""),
        )


def _known(data: Mapping[str, Any], cls: type, where: str, extra: tuple[str, ...] = ()) -> None:
    """Raise on a key that names no field of cls, so a typo does not fall back to a default."""
    unknown = sorted(set(data) - {f.name for f in fields(cls)} - set(extra))
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown}")


def _table(data: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    data = data.get("factors", data)
    return {p: {r: float(v) for r, v in column.items()} for p, column in data.items()}


def _model(data: Mapping[str, Any]) -> SiteModel | LadderModel:
    common = {"status": data.get("status", "assumed"), "source": data.get("source", "")}
    if data.get("kind") == "ladder" or "rate" in data:
        _known(data, LadderModel, "ladder model", ("kind",))
        return LadderModel(
            rate=float(data.get("rate", 1.0)),
            residue_factors={r: float(v) for r, v in data.get("residue_factors", {}).items()},
            blocked_p1=data.get("blocked_p1", ""),
            blocked_p1_prime=data.get("blocked_p1_prime", "P"),
            **common,
        )
    _known(data, SiteModel, "site model")
    for c in data.get("context", ()):
        _known(c, CountFactor, "context factor")
    return SiteModel(
        mode=data.get("mode", "rule"),
        matrix=data.get("matrix"),
        matrix_positions=tuple(data.get("matrix_positions", specificity.POSITIONS)),
        factors=_table(data.get("factors", {})),
        context=tuple(
            CountFactor(
                positions=tuple(c["positions"]),
                residues=c["residues"],
                factors=tuple(float(v) for v in c["factors"]),
                absent=None if c.get("absent") is None else float(c["absent"]),
                status=c.get("status", "assumed"),
                source=c.get("source", ""),
            )
            for c in data.get("context", ())
        ),
        **common,
    )


def _stage(data: Mapping[str, Any]) -> Stage:
    _known(data, Stage, "stage")
    shares = data.get("shares")
    return Stage(
        kind=data.get("kind", "endo"),
        preparation=data.get("preparation"),
        components=tuple(data.get("components", ())),
        dh_share=float(data.get("dh_share", 1.0)),
        allocation=data.get("allocation"),
        intact_fraction=(
            None if data.get("intact_fraction") is None else float(data["intact_fraction"])
        ),
        shares=None if shares is None else {k: float(v) for k, v in shares.items()},
        split_dipeptides=bool(data.get("split_dipeptides", False)),
        status=data.get("status", "assumed"),
        source=data.get("source", ""),
    )


def load_matrices() -> dict[str, dict[str, dict[str, float]]]:
    if not MATRICES.exists():
        return {}
    raw = tomllib.loads(MATRICES.read_text())
    return {name: _table(entry) for name, entry in raw.items()}


def presets() -> dict[str, Any]:
    return dict(tomllib.loads(CONFIG.read_text())["presets"])


def preset(name: str) -> EngineParams:
    """A named preset from configs/engine.toml, with the matrices its models name."""
    entries = presets()
    if name not in entries:
        raise ValueError(f"no engine preset '{name}'; presets: {sorted(entries)}")
    params = EngineParams.from_dict({**entries[name], "name": name})
    named = {m.matrix for m in params.models.values() if isinstance(m, SiteModel) and m.matrix}
    if named:
        available = load_matrices()
        missing = sorted(named - set(available))
        if missing:
            raise ValueError(f"preset '{name}' names matrices not in {MATRICES.name}: {missing}")
        params = replace(params, matrices={m: available[m] for m in sorted(named)})
    return params


def problems(params: EngineParams, preparations: Mapping[str, enzymes.Preparation]) -> list[str]:
    where = f"engine[{params.name or 'params'}]"
    found = []
    if params.allocation not in ALLOCATIONS:
        found.append(f"{where}: allocation must be one of {ALLOCATIONS}")
    if not 0.0 <= params.intact_fraction < 1.0:
        found.append(f"{where}: intact_fraction must be in [0, 1)")
    if params.min_copies < 0:
        found.append(f"{where}: min_copies must be >= 0")
    for key, model in params.models.items():
        found += specificity.model_problems(f"{where}.models.{key}", model)
        if isinstance(model, SiteModel) and model.matrix and model.matrix not in params.matrices:
            found.append(f"{where}.models.{key}: matrix '{model.matrix}' not supplied")
    for name, table in params.matrices.items():
        found += specificity.table_problems(f"{where}.matrices.{name}", table)
    for key, stages in params.plans.items():
        found += plan_problems(f"{where}.plans.{key}", key, stages, preparations, params)
    return found


def plan_problems(
    where: str,
    key: str,
    stages: tuple[Stage, ...],
    preparations: Mapping[str, enzymes.Preparation],
    params: EngineParams,
) -> list[str]:
    found = []
    if key not in preparations:
        found.append(f"{where}: no preparation '{key}'")
        return found
    if abs(sum(s.dh_share for s in stages) - 1.0) > 1e-9:
        found.append(f"{where}: stage dh_share values must sum to 1")
    seen_exo = False
    for index, stage in enumerate(stages):
        at = f"{where}[{index}]"
        if stage.kind not in KINDS:
            found.append(f"{at}: kind must be one of {KINDS}")
            continue
        if stage.kind == "exo":
            seen_exo = True
        elif seen_exo:
            found.append(f"{at}: an endo stage after an exo stage is not supported")
        if not 0.0 <= stage.dh_share <= 1.0:
            found.append(f"{at}: dh_share must be in [0, 1]")
        if stage.allocation is not None and stage.allocation not in ALLOCATIONS:
            found.append(f"{at}: allocation must be one of {ALLOCATIONS}")
        phi = stage.intact_fraction
        if phi is not None and not (stage.kind == "endo" and 0.0 <= phi < 1.0):
            found.append(f"{at}: intact_fraction is for endo stages and must be in [0, 1)")
        if stage.status not in specificity.STATUSES:
            found.append(f"{at}: status '{stage.status}' is not one of {specificity.STATUSES}")
        source = preparations.get(stage.preparation or key)
        if source is None:
            found.append(f"{at}: no preparation '{stage.preparation}'")
            continue
        try:
            components = stage_components(stage, source)
        except ValueError as error:
            found.append(f"{at}: {error}")
            continue
        if stage.shares is not None:
            names = {c.name for c in components}
            if set(stage.shares) != names:
                found.append(f"{at}: shares must name exactly the stage's components {names}")
            if any(v < 0 for v in stage.shares.values()) or sum(stage.shares.values()) <= 0:
                found.append(f"{at}: shares must be >= 0 with a positive sum")
        for component in components:
            try:
                params.model(source.key, component)
            except ValueError as error:
                found.append(f"{at}: {error}")
    return found


def stage_components(
    stage: Stage, preparation: enzymes.Preparation
) -> tuple[enzymes.Component, ...]:
    """The stage's components of its kind, all of them when the stage names none."""
    exo = stage.kind == "exo"
    pool = tuple(c for c in preparation.components if c.is_exo == exo)
    if not stage.components:
        if not pool:
            raise ValueError(f"{preparation.key} has no {stage.kind}peptidase component")
        return pool
    by_name = {c.name: c for c in pool}
    unknown = [name for name in stage.components if name not in by_name]
    if unknown:
        raise ValueError(f"{preparation.key} has no {stage.kind} component {unknown}")
    return tuple(by_name[name] for name in stage.components)
