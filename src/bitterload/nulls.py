"""Null and control digests behind the same contract as the engine (digest.Digester).

  complete           every endo site of every non-native chain cut, whatever the DH (exact);
                     assumed: exo stages and phi are dropped, so it is the endo limit only
  random cleavage    every bond equally likely, at the matched DH; one endo stage, phi = 0, no
                     exo pass (exact)
  shuffled substrate each chain's residues shuffled with a generator seeded from the seed and
                     the chain id, then digested by the base engine (exact given the shuffle)
  length-matched     the base engine's molecules sampled, and each molecule's pieces laid back
                     along its chain in random order: the model's length distribution and DH
                     with positions drawn at random. No closed form: seeded Monte Carlo with
                     spec.replicates molecules per chain (engine.Engine(retile=True))

Native peptides stay native in every null; the shuffled substrate shuffles them too.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import pandas as pd

from bitterload import parameters
from bitterload.digest import DigestSpec
from bitterload.engine import Engine
from bitterload.enzymes import Preparation
from bitterload.parameters import EngineParams, Stage
from bitterload.ruledigest import Digest, chain_rng
from bitterload.specificity import SiteModel
from bitterload.substrate import Chain

NULLS = ("complete", "random-cleavage", "shuffled-substrate", "length-matched")


def complete(params: EngineParams, shares: Mapping[str, float] | None = None) -> Engine:
    return Engine(params, shares=shares, complete=True)


def random_params(params: EngineParams, preparation: Preparation) -> EngineParams:
    """params with the preparation's endo components made non-specific in one endo stage."""
    stage = Stage(
        kind="endo",
        intact_fraction=0.0,
        status="assumed",
        source="random-cleavage null: every bond equally likely",
    )
    components = parameters.stage_components(stage, preparation)
    flat = SiteModel(mode="matrix", status="assumed", source="random-cleavage null")
    models = {**params.models, **{f"{preparation.key}/{c.name}": flat for c in components}}
    return replace(params, models=models, plans={**params.plans, preparation.key: (stage,)})


@dataclass(frozen=True)
class RandomCleavage:
    params: EngineParams
    shares: Mapping[str, float] | None = None

    def digest(
        self, spec: DigestSpec, chains: list[Chain], preparation: Preparation
    ) -> pd.DataFrame:
        return self.run(spec, chains, preparation).peptidome

    def run(self, spec: DigestSpec, chains: list[Chain], preparation: Preparation) -> Digest:
        engine = Engine(random_params(self.params, preparation), shares=self.shares)
        return engine.run(replace(spec, mechanism="one-by-one"), chains, preparation)


def shuffled(chains: list[Chain], seed: int) -> list[Chain]:
    """Each chain with its residues in a random order, seeded per chain."""
    out = []
    for chain in chains:
        order = chain_rng(seed, chain.chain_id).permutation(chain.length)
        out.append(replace(chain, sequence="".join(chain.sequence[i] for i in order)))
    return out


@dataclass(frozen=True)
class ShuffledSubstrate:
    base: Engine
    seed: int = 0

    def digest(
        self, spec: DigestSpec, chains: list[Chain], preparation: Preparation
    ) -> pd.DataFrame:
        return self.run(spec, chains, preparation).peptidome

    def run(self, spec: DigestSpec, chains: list[Chain], preparation: Preparation) -> Digest:
        return self.base.run(spec, shuffled(chains, self.seed), preparation)


def length_matched(params: EngineParams, shares: Mapping[str, float] | None = None) -> Engine:
    return Engine(params, shares=shares, method="monte-carlo", retile=True)


def build(
    name: str, params: EngineParams, shares: Mapping[str, float] | None = None, seed: int = 0
) -> Engine | RandomCleavage | ShuffledSubstrate:
    """A null digester by name (NULLS)."""
    if name == "complete":
        return complete(params, shares)
    if name == "random-cleavage":
        return RandomCleavage(params, shares)
    if name == "shuffled-substrate":
        return ShuffledSubstrate(Engine(params, shares=shares), seed)
    if name == "length-matched":
        return length_matched(params, shares)
    raise ValueError(f"no null '{name}'; nulls: {NULLS}")
