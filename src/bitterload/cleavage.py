"""Cleavage rules on sequences: which bonds of a chain a preparation's endopeptidases can cut.

Bond i joins residues i and i + 1 (0-based), so P2 is sequence[i - 1], P1 is sequence[i], P1' is
sequence[i + 1] and P2' is sequence[i + 2]. A bond is a site of a component when every key of
its rule holds; it is a site of a preparation when it is a site of any endopeptidase component.
"""

from __future__ import annotations

from itertools import pairwise

from bitterload.enzymes import Component, Preparation

SITE_KEYS = ("p1", "p2", "p1_prime")  # keys that make a site; block keys only veto one


def endopeptidases(preparation: Preparation) -> tuple[Component, ...]:
    return tuple(c for c in preparation.components if not c.is_exo)


def exopeptidases(preparation: Preparation) -> tuple[Component, ...]:
    return tuple(c for c in preparation.components if c.is_exo)


def is_site(rule: dict[str, str], sequence: str, bond: int) -> bool:
    """Whether an endopeptidase rule cuts the bond after residue `bond`."""
    if not any(key in rule for key in SITE_KEYS):
        raise ValueError(f"rule {rule} names no residue that makes a site")
    residues = {
        "p1": sequence[bond],
        "p2": sequence[bond - 1] if bond > 0 else "",
        "p1_prime": sequence[bond + 1],
        "p2_prime": sequence[bond + 2] if bond + 2 < len(sequence) else "",
    }
    for key in SITE_KEYS:
        if key in rule and not (residues[key] and residues[key] in rule[key]):
            return False
    for key, position in (("block_p1_prime", "p1_prime"), ("block_p2_prime", "p2_prime")):
        if key in rule and residues[position] and residues[position] in rule[key]:
            return False
    return True


def sites(sequence: str, components: tuple[Component, ...]) -> list[int]:
    """Sorted bond indices that match the rule of at least one endopeptidase component."""
    if any(c.is_exo for c in components):
        raise ValueError("exopeptidase components have no endo sites")
    return [
        bond
        for bond in range(len(sequence) - 1)
        if any(is_site(c.rule, sequence, bond) for c in components)
    ]


def spans(length: int, cut_bonds: list[int]) -> list[tuple[int, int]]:
    """Half-open residue spans of the fragments left by cutting the given sorted bonds."""
    bounds = [0, *(bond + 1 for bond in cut_bonds), length]
    return list(pairwise(bounds))
