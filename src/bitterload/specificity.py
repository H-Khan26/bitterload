"""Site weights: the relative rate at which one enzyme component cuts each bond of a chain.

A component's specificity is a set of position-specific multiplicative factors over P4 to P4'.
A 0/1 rule, a position-specific scoring matrix and a rule with fitted per-residue factors are
the same object, a SiteModel, combined with the component's rule from configs/enzymes.toml:

  mode "rule"    weight = rule mask x context factors x fitted factors (no matrix)
  mode "mask"    weight = rule mask x matrix x context factors x fitted factors
  mode "matrix"  weight = matrix x context factors x fitted factors (the rule is ignored)

A residue that a table does not list has factor 1, as does a position beyond the chain end
(context factors may give such positions their own factor). With mode "matrix" and no matrix
every bond weighs 1: the random-cleavage null. Exopeptidase components have a LadderModel instead:
a relative rate, per-residue factors on the residue at P1, and the residues that stop them.

Positions follow cleavage.py: bond i joins residues i and i + 1, so P1 is sequence[i].
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from bitterload import chem, cleavage
from bitterload.enzymes import Component

POSITIONS = ("P4", "P3", "P2", "P1", "P1'", "P2'", "P3'", "P4'")
OFFSET = {name: index - 3 for index, name in enumerate(POSITIONS)}  # residue index minus bond
MODES = ("rule", "mask", "matrix")
RESIDUES = "ACDEFGHIKLMNPQRSTVWY"
STATUSES = ("cited", "derived", "assumed", "fitted")

Table = Mapping[str, Mapping[str, float]]  # position -> residue -> factor


@dataclass(frozen=True)
class CountFactor:
    """Factor by how many of `positions` hold a residue from `residues`.

    factors[n] applies when n positions match, so len(factors) == len(positions) + 1. When any
    listed position lies beyond the chain end, `absent` applies instead (if given). For the
    trypsin rule of configs/engine.toml the absent value is assumed (see the note there).
    """

    positions: tuple[str, ...]
    residues: str
    factors: tuple[float, ...]
    absent: float | None = None
    status: str = "assumed"
    source: str = ""


@dataclass(frozen=True)
class SiteModel:
    """Specificity of one endopeptidase component; `matrix` names an entry of the matrices."""

    mode: str = "rule"
    matrix: str | None = None
    matrix_positions: tuple[str, ...] = POSITIONS  # positions of the matrix that apply
    factors: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    context: tuple[CountFactor, ...] = ()
    status: str = "assumed"
    source: str = ""


@dataclass(frozen=True)
class LadderModel:
    """An exopeptidase: aminopeptidase (removes P1 = the N-terminal residue) or dipeptidyl
    peptidase (removes the N-terminal dipeptide; P1 is its second residue).

    `rate` is relative to the other exopeptidases of the same stage; `residue_factors` scale it
    by the residue at P1. A step is blocked when P1 is in `blocked_p1` or P1' in
    `blocked_p1_prime`; the component's rule p1 (if any) is a mask on P1.
    """

    rate: float = 1.0
    residue_factors: Mapping[str, float] = field(default_factory=dict)
    blocked_p1: str = ""
    blocked_p1_prime: str = "P"
    status: str = "assumed"
    source: str = ""


def encode(sequence: str) -> np.ndarray:
    """Residue indices into RESIDUES."""
    lookup = {residue: index for index, residue in enumerate(RESIDUES)}
    return np.fromiter((lookup[r] for r in sequence), dtype=np.int64, count=len(sequence))


def table_factors(codes: np.ndarray, table: Table, positions: tuple[str, ...]) -> np.ndarray:
    """Product over the listed positions of the table's factor for each bond's residue."""
    bonds = len(codes) - 1
    weight = np.ones(max(bonds, 0))
    for position in positions:
        column = table.get(position)
        if not column:
            continue
        values = np.array([float(column.get(r, 1.0)) for r in RESIDUES])
        index = np.arange(bonds) + OFFSET[position]
        inside = (index >= 0) & (index < len(codes))
        weight[inside] *= values[codes[index[inside]]]
    return weight


def context_factors(sequence: str, rule: CountFactor) -> np.ndarray:
    bonds = len(sequence) - 1
    counts = np.zeros(max(bonds, 0), dtype=np.int64)
    absent = np.zeros(max(bonds, 0), dtype=bool)
    member = np.array([r in rule.residues for r in sequence], dtype=bool)
    for position in rule.positions:
        index = np.arange(bonds) + OFFSET[position]
        inside = (index >= 0) & (index < len(sequence))
        absent |= ~inside
        counts[inside] += member[index[inside]]
    weight = np.asarray(rule.factors, dtype=float)[counts]
    if rule.absent is not None:
        weight[absent] = rule.absent
    return weight


def rule_mask(sequence: str, component: Component) -> np.ndarray:
    """1 where the component's rule makes a site, else 0 (cleavage.is_site)."""
    return np.array(
        [cleavage.is_site(component.rule, sequence, bond) for bond in range(len(sequence) - 1)],
        dtype=float,
    )


def bond_weights(
    sequence: str, component: Component, model: SiteModel, matrices: Mapping[str, Table]
) -> np.ndarray:
    """Relative cut rate of every bond of a chain by one endopeptidase component."""
    if component.is_exo:
        raise ValueError(f"{component.name} is an exopeptidase; it has no bond weights")
    if model.mode not in MODES:
        raise ValueError(f"mode '{model.mode}' is not one of {MODES}")
    if len(sequence) < 2:
        return np.zeros(0)
    codes = encode(sequence)
    weight = np.ones(len(sequence) - 1)
    if model.mode in {"rule", "mask"}:
        weight *= rule_mask(sequence, component)
    if model.mode in {"mask", "matrix"} and model.matrix is not None:
        if model.matrix not in matrices:
            raise ValueError(f"matrix '{model.matrix}' is not among the matrices supplied")
        weight *= table_factors(codes, matrices[model.matrix], tuple(model.matrix_positions))
    for rule in model.context:
        weight *= context_factors(sequence, rule)
    if model.factors:
        weight *= table_factors(codes, model.factors, POSITIONS)
    return weight


def ladder_rates(
    sequence: str, component: Component, model: LadderModel
) -> tuple[np.ndarray, np.ndarray]:
    """Per N-terminal position s, the relative rate of an aminopeptidase step (s -> s + 1) and
    of a dipeptidyl step (s -> s + 2); one of the two is zero for a given component."""
    length = len(sequence)
    amino, dipeptidyl = np.zeros(length), np.zeros(length)
    action = component.rule.get("exo")
    mask_p1 = component.rule.get("p1")
    if action == "aminopeptidase":
        target, step = amino, 1
    elif action == "dipeptidyl":
        target, step = dipeptidyl, 2
    else:
        raise ValueError(f"{component.name} is not an exopeptidase")
    for s in range(length - step):
        p1, p1_prime = sequence[s + step - 1], sequence[s + step]
        if mask_p1 is not None and p1 not in mask_p1:
            continue
        if p1 in model.blocked_p1 or p1_prime in model.blocked_p1_prime:
            continue
        target[s] = model.rate * float(model.residue_factors.get(p1, 1.0))
    return amino, dipeptidyl


def table_problems(name: str, table: Table) -> list[str]:
    found = []
    for position, column in table.items():
        if position not in POSITIONS:
            found.append(f"{name}: unknown position '{position}'")
        for residue, value in column.items():
            if not chem.is_canonical(residue) or len(residue) != 1:
                found.append(f"{name}.{position}: '{residue}' is not one amino-acid code")
            if not (np.isfinite(value) and value >= 0):
                found.append(f"{name}.{position}.{residue}: factor {value} is not >= 0")
    return found


def model_problems(name: str, model: SiteModel | LadderModel) -> list[str]:
    found = []
    if model.status not in STATUSES:
        found.append(f"{name}: status '{model.status}' is not one of {STATUSES}")
    if isinstance(model, LadderModel):
        if not model.rate >= 0:
            found.append(f"{name}: rate must be >= 0")
        return found
    if model.mode not in MODES:
        found.append(f"{name}: mode '{model.mode}' is not one of {MODES}")
    if model.mode == "rule" and model.matrix is not None:
        found.append(f"{name}: mode 'rule' takes no matrix")
    found += [f"{name}: unknown position '{p}'" for p in model.matrix_positions if p not in OFFSET]
    found += table_problems(f"{name}.factors", model.factors)
    for rule in model.context:
        if len(rule.factors) != len(rule.positions) + 1:
            found.append(f"{name}: context factors need one value per count 0..positions")
        if any(p not in OFFSET for p in rule.positions):
            found.append(f"{name}: context names an unknown position")
        if rule.status not in STATUSES:
            found.append(f"{name}: context status '{rule.status}' is not one of {STATUSES}")
    return found
