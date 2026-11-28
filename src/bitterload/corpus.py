"""Sensory corpus: published enzyme treatments with measured hydrolysate bitterness.

Inputs (treatments) and outcomes (bitterness) are separate tables. Development studies are
always readable. Outcomes of every other role are released only once predictions are locked,
so no modelling choice can be tuned against the data that will judge it.
"""

from __future__ import annotations

import pandas as pd

from bitterload import paths, prereg, schema

DIRECTORY = paths.CURATED / "corpus"
OPEN_ROLES = frozenset({"development"})


def studies() -> pd.DataFrame:
    return schema.read_csv(DIRECTORY / "studies.csv", schema.STUDIES)


def treatments(roles: tuple[str, ...] = schema.ROLES) -> pd.DataFrame:
    """Model inputs for the studies with the given roles."""
    wanted = studies().loc[lambda s: s["role"].isin(roles), ["study_id", "role"]]
    table = schema.read_csv(DIRECTORY / "treatments.csv", schema.TREATMENTS)
    return table.merge(wanted, on="study_id")


def outcomes(roles: tuple[str, ...] = ("development",)) -> pd.DataFrame:
    """Measured bitterness joined to its treatments; sealed roles need a prediction lock."""
    sealed = set(roles) - OPEN_ROLES
    if sealed and prereg.state() != "locked":
        raise PermissionError(
            f"outcomes for {sorted(sealed)} are sealed until predictions are locked "
            f"(prereg state: {prereg.state()})"
        )
    table = schema.read_csv(DIRECTORY / "outcomes.csv", schema.OUTCOMES)
    return treatments(roles).merge(table, on="treatment_id")
