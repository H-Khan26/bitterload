"""Enzyme preparations: constituent activities, starting cleavage rules and how each is known.

Definitions live in configs/enzymes.toml so that every rule the simulator applies is a reviewed,
versioned assertion with a source.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field

from bitterload import chem, paths

CONFIG = paths.CONFIGS / "enzymes.toml"
MODEL_CLASSES = ("a", "b", "c")
SITE_KEYS = ("p1", "p2", "p1_prime")  # residues that make a site
BLOCK_KEYS = ("block_p1_prime", "block_p2_prime")  # residues that veto one
RESIDUE_KEYS = SITE_KEYS + BLOCK_KEYS
EXO_ACTIONS = ("aminopeptidase", "dipeptidyl")


@dataclass(frozen=True)
class Component:
    name: str
    merops_id: str
    rule: dict[str, str]
    source: str
    merops: tuple[int, ...] = ()

    @property
    def is_exo(self) -> bool:
        return "exo" in self.rule


@dataclass(frozen=True)
class Preparation:
    key: str
    label: str
    model_class: str
    aliases: tuple[str, ...]
    note: str = ""
    components: tuple[Component, ...] = field(default_factory=tuple)

    @property
    def simulable(self) -> bool:
        return self.model_class in {"a", "b"} and bool(self.components)


def load() -> dict[str, Preparation]:
    raw = tomllib.loads(CONFIG.read_text())
    preparations = {}
    for key, entry in raw.items():
        components = tuple(
            Component(
                name=c["name"],
                merops_id=c["merops_id"],
                rule=dict(c["rule"]),
                source=c["source"],
                merops=tuple(c.get("merops", ())),
            )
            for c in entry.get("components", ())
        )
        preparations[key] = Preparation(
            key=key,
            label=entry["label"],
            model_class=entry["model_class"],
            aliases=tuple(alias.lower() for alias in entry["aliases"]),
            note=entry.get("note", ""),
            components=components,
        )
    return preparations


def resolve(name: str, preparations: dict[str, Preparation]) -> Preparation | None:
    """Map a preparation name as a paper writes it to a definition, by longest alias prefix."""
    lowered = name.lower()
    best: tuple[int, Preparation] | None = None
    for preparation in preparations.values():
        for alias in preparation.aliases:
            if lowered.startswith(alias) and (best is None or len(alias) > best[0]):
                best = (len(alias), preparation)
    return best[1] if best else None


def problems(preparations: dict[str, Preparation]) -> list[str]:
    found = []
    for preparation in preparations.values():
        where = f"enzymes.{preparation.key}"
        if preparation.model_class not in MODEL_CLASSES:
            found.append(f"{where}: model_class must be one of {MODEL_CLASSES}")
        if preparation.model_class != "c" and not preparation.components:
            found.append(f"{where}: class {preparation.model_class} needs components")
        for component in preparation.components:
            rule = component.rule
            unknown = set(rule) - set(RESIDUE_KEYS) - {"exo"}
            if unknown:
                found.append(f"{where}.{component.name}: unknown rule keys {sorted(unknown)}")
            if "exo" in rule and rule["exo"] not in EXO_ACTIONS:
                found.append(f"{where}.{component.name}: exo must be one of {EXO_ACTIONS}")
            if "exo" not in rule and not set(SITE_KEYS) & set(rule):
                found.append(f"{where}.{component.name}: endopeptidase rule makes no site")
            for key in RESIDUE_KEYS:
                if key in rule and not chem.is_canonical(rule[key]):
                    found.append(f"{where}.{component.name}.{key}: not amino-acid codes")
    return found
