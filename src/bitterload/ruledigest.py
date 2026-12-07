"""Rule-level digestion engine (Phase 1): uniform cleavage probability over a chain's sites.

A site is any bond matched by the rule of at least one endopeptidase component of the
preparation. Exopeptidase components are not simulated here; that pass belongs to Phase 3, and
the diagnostics name every component left out. Each chain gets one probability p from the
reported DH (digest.cleaved_bond_fraction, digest.site_probability), and every site of every
simulated molecule is cut independently with probability p ("one-by-one"). Every chain loses
the same mmol of bonds per gram (DH x h_tot_reported), so its bond fraction uses its own h_tot.

When p > 1 specific cleavage cannot reach the DH on that chain. The chain is simulated at p = 1
and its diagnostics row carries the raw p and the bond fraction actually reached. Native
peptides are not digested; they enter the peptidome with origin "native", and their bonds stay
intact, so the mixture's DH reached falls short of the target by their mass share.

Abundances are µmol per gram of substrate protein, from the mixture's mass shares per parent
protein (mixture.py). Each chain is digested `replicates` times as single molecules with a
generator seeded from spec.seed and the chain id, so one chain's draws do not depend on which
other chains are present.
"""

from __future__ import annotations

import zlib
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from bitterload import chem, cleavage, mixture, schema
from bitterload.digest import DigestSpec, cleaved_bond_fraction, site_probability
from bitterload.enzymes import Preparation
from bitterload.substrate import Chain

MECHANISM = "one-by-one"


@dataclass(frozen=True)
class ChainDigest:
    spans: dict[tuple[int, int], float]  # mean copies of each fragment span per chain molecule
    mean_cuts: float  # mean bonds cut per chain molecule


@dataclass(frozen=True)
class Digest:
    peptidome: pd.DataFrame  # schema.PEPTIDOME
    diagnostics: pd.DataFrame  # schema.DIGEST_DIAGNOSTICS


def chain_rng(seed: int, chain_id: str) -> np.random.Generator:
    """Private generator for one chain, derived from the run seed and the chain id."""
    return np.random.default_rng(
        np.random.SeedSequence(seed, spawn_key=(zlib.crc32(chain_id.encode()),))
    )


def digest_chain(
    length: int, sites: list[int], p: float, replicates: int, rng: np.random.Generator
) -> ChainDigest:
    """Cut each site of `replicates` molecules independently with probability p."""
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"site probability {p} outside [0, 1]")
    site_array = np.asarray(sites, dtype=np.int64)
    cut = rng.random((replicates, len(sites))) < p
    counts: Counter[tuple[int, int]] = Counter()
    for row in cut:
        counts.update(cleavage.spans(length, site_array[row].tolist()))
    return ChainDigest(
        spans={span: n / replicates for span, n in counts.items()},
        mean_cuts=float(cut.sum()) / replicates,
    )


@dataclass(frozen=True)
class RuleDigester:
    """Digester for schema.PEPTIDOME; shares are mass shares per parent protein accession.

    Without shares every parent protein gets an equal mass share (mixture.equal_shares).
    """

    shares: Mapping[str, float] | None = None

    def digest(
        self, spec: DigestSpec, chains: list[Chain], preparation: Preparation
    ) -> pd.DataFrame:
        return self.run(spec, chains, preparation).peptidome

    def run(self, spec: DigestSpec, chains: list[Chain], preparation: Preparation) -> Digest:
        if spec.mechanism != MECHANISM:
            raise ValueError(
                f"mechanism '{spec.mechanism}' is not implemented; the rule-level engine "
                f"supports only '{MECHANISM}'"
            )
        if spec.replicates < 1:
            raise ValueError("replicates must be at least 1")
        if not preparation.simulable:
            raise ValueError(
                f"{preparation.key} (class {preparation.model_class}) is not simulable"
            )
        endo = cleavage.endopeptidases(preparation)
        if not endo:
            raise ValueError(f"{preparation.key} has no endopeptidase component")
        ignored = "; ".join(c.name for c in cleavage.exopeptidases(preparation)) or None

        abundance = mixture.chain_umol_per_g(
            chains, self.shares if self.shares is not None else mixture.equal_shares(chains)
        )
        simulated: dict[str, float] = {}
        native: dict[str, float] = {}
        rows = []
        for chain in chains:
            umol = abundance[chain.chain_id]
            bonds = chain.length - 1
            chain_sites = cleavage.sites(chain.sequence, endo)
            target = cleaved_bond_fraction(
                spec.dh_percent, spec.h_tot_reported, chem.bonds_per_gram(chain.sequence)
            )
            p_raw = site_probability(target, bonds, len(chain_sites))
            if chain.native_peptide:
                status, p_used, cuts = "native", 0.0, 0.0
                if umol > 0:
                    native[chain.sequence] = native.get(chain.sequence, 0.0) + umol
            else:
                status = "cut" if p_raw <= 1.0 else "saturated"
                p_used = min(p_raw, 1.0)
                result = digest_chain(
                    chain.length,
                    chain_sites,
                    p_used,
                    spec.replicates,
                    chain_rng(spec.seed, chain.chain_id),
                )
                cuts = result.mean_cuts
                for (start, end), copies in result.spans.items():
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
                    "sites": len(chain_sites),
                    "bond_fraction_target": target,
                    "p_raw": p_raw,
                    "p_used": p_used,
                    "bond_fraction_expected": p_used * len(chain_sites) / bonds,
                    "bond_fraction_simulated": cuts / bonds,
                    "ignored_components": ignored,
                }
            )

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
        return Digest(
            peptidome=schema.validate(peptidome, schema.PEPTIDOME),
            diagnostics=schema.validate(diagnostics, schema.DIGEST_DIAGNOSTICS),
        )


def summary(digest: Digest, h_tot_reported: float) -> dict[str, float]:
    """Mass balance and DH reached by a digest, per gram of substrate protein.

    Peptide mass equals 1 g plus the water of hydrolysis when the bookkeeping is right.
    """
    peptidome, diagnostics = digest.peptidome, digest.diagnostics
    masses = peptidome["peptide"].map(lambda s: chem.peptide_mass(s, monoisotopic=False))
    bonds_cut_umol = float(
        (
            diagnostics["umol_per_g_protein"]
            * diagnostics["bond_fraction_simulated"]
            * diagnostics["bonds"]
        ).sum()
    )
    return {
        "peptides": float(len(peptidome)),
        "peptide_g_per_g_protein": float((peptidome["umol_per_g_protein"] * masses).sum() * 1e-6),
        "water_g_per_g_protein": bonds_cut_umol * 1e-6 * chem.WATER_MASS[1],
        "bonds_cut_mmol_per_g": bonds_cut_umol / 1000.0,
        "dh_reached_percent": bonds_cut_umol / 1000.0 / h_tot_reported * 100.0,
    }
