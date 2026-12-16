"""Gate 3 stage 3: the fitted preset check, the sensitivity table, the figure, and what the
simulator cannot see.

Sensitivity scenarios (primary evaluations, fitted parameters unless the scenario changes them):
  allocation shared / per-chain   every preparation's exposure allocation set to one choice
  phi 0 / phi 0.5                 BLP and pepsin intact fraction set to the value
  potato shares riBAQ             the LC-MS/MS (riBAQ, molar) class shares of Garcia-Moreno et
                                  al. 2020 Table 3 instead of the SDS-PAGE ones, converted to
                                  mass with each class's mean protein mass (assumed conversion)
  DH -1.5 / +1.5                  every sample simulated 1.5 DH points lower or higher (samples
                                  whose DH would not stay above zero are left out)
  no matched rows                 potato rows identified by matching between runs dropped
  Butre cells implied             the three flagged Annex 4 cells at their implied values
  pepsin DH to stated max         derived pepsin DH scaled so each series ends at its stated
                                  DH maximum

What the simulator cannot see: for pea and soy digested to DH 5, 10 and 15% (of the
substrate's own peptide bonds) by trypsin, Alcalase and Neutrase under the fitted preset, the
share of simulated molar abundance and of mass in peptides shorter than seven residues (free
amino acids included), which no dataset here observes for an industrial protease.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bitterload import (
    chem,
    digest,
    enzymes,
    gate3,
    gate3fit,
    mixture,
    parameters,
    specificity,
    substrate,
)
from bitterload.engine import Engine
from bitterload.gate3 import Evaluation, Observed
from bitterload.parameters import EngineParams

SENSITIVITY_RESAMPLES = 1000
# Garcia-Moreno et al. 2020 Sci. Rep. 10:690 Table 3, LC-MS/MS riBAQ column (molar %), as
# configs/substrates/potato.toml quotes it.
RIBAQ_PERCENT = {"patatin": 29.0, "kunitz": 51.0, "pin": 1.7, "mcpi": 0.0, "lipoxygenase": 1.4}
CANNOT_SEE_SUBSTRATES = ("pea", "soy")
CANNOT_SEE_ENZYMES = ("trypsin", "alcalase", "neutrase")
CANNOT_SEE_DH = (5.0, 10.0, 15.0)
SHORTER_THAN = 7
# Figure colours: observed in neutral ink, then the first three categorical slots of the
# dataviz reference palette (validated all-pairs) for model, complete and random cleavage.
COLOURS = {
    "observed": "#3d3d3d",
    "model": "#257de0",
    "complete": "#f47230",
    "random-cleavage": "#00b894",
}


# ---- Parameter edits --------------------------------------------------------------------------


def set_allocation(params: EngineParams, allocation: str) -> EngineParams:
    """One allocation for every preparation: the default and every plan stage."""
    plans = {
        key: tuple(replace(s, allocation=None) for s in stages)
        for key, stages in params.plans.items()
    }
    return replace(params, allocation=allocation, plans=plans)


PHI_SETS = ("blp", "pepsin")  # the parameter sets whose phi was fitted


def set_phi(params: Mapping[str, EngineParams], phi: float) -> dict[str, EngineParams]:
    """phi of BLP and pepsin only; BLP's lives in the default phi, so only its own set moves."""
    out = dict(params)
    for name in PHI_SETS:
        out[name] = gate3fit.with_phi(params[name], name, phi)
    return out


def ribaq_shares() -> dict[str, float]:
    """Potato mass shares from the riBAQ (molar) class shares, split equally per accession."""
    chains = substrate.build(gate3.POTATO_SUBSTRATE)
    mass: dict[str, float] = {}
    klass: dict[str, str] = {}
    for chain in chains:
        mass[chain.accession] = mass.get(chain.accession, 0.0) + chem.peptide_mass(
            chain.sequence, monoisotopic=False
        )
        klass[chain.accession] = chain.protein_class
    shares = {}
    for name, percent in RIBAQ_PERCENT.items():
        members = [a for a, c in klass.items() if c == name]
        class_mass = percent * float(np.mean([mass[a] for a in members]))
        for accession in members:
            shares[accession] = class_mass / len(members)
    total = sum(shares.values())
    return {a: v / total for a, v in shares.items()}


def pepsin_to_stated_max(samples: Mapping[str, Observed]) -> dict[str, Observed]:
    out = dict(samples)
    pepsin = [s for s in samples.values() if s.dataset == "vreeke2023-pepsin"]
    for series in {s.series for s in pepsin}:
        members = [s for s in pepsin if s.series == series]
        last = max(s.time_s or 0.0 for s in members)
        end = float(np.mean([s.dh_percent for s in members if s.time_s == last]))
        target = members[0].stated_dh_max
        if target is None or end <= 0:
            continue
        for s in members:
            out[s.sample_id] = replace(s, dh_percent=s.dh_percent * target / end)
    return out


# ---- Sensitivity -------------------------------------------------------------------------------


def sensitivity(
    evaluations: list[Evaluation],
    samples: Mapping[str, Observed],
    fitted: Mapping[str, EngineParams],
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    primary = [e for e in evaluations if e.tier == "primary"]

    def each(edit: Any) -> dict[str, EngineParams]:
        return {name: edit(params) for name, params in fitted.items()}

    unmatched = {**samples, **gate3.potato_samples(matched=False)}
    scenarios: list[tuple[str, dict[str, EngineParams], Mapping[str, Observed], Any, float]] = [
        ("base (fitted)", dict(fitted), samples, None, 0.0),
        ("allocation shared", each(lambda p: set_allocation(p, "shared")), samples, None, 0.0),
        (
            "allocation per-chain",
            each(lambda p: set_allocation(p, "per-chain")),
            samples,
            None,
            0.0,
        ),
        ("phi 0 (BLP, pepsin)", set_phi(fitted, 0.0), samples, None, 0.0),
        ("phi 0.5 (BLP, pepsin)", set_phi(fitted, 0.5), samples, None, 0.0),
        ("potato shares riBAQ", dict(fitted), samples, ribaq_shares(), 0.0),
        ("DH -1.5", dict(fitted), samples, None, -1.5),
        ("DH +1.5", dict(fitted), samples, None, 1.5),
        (
            "no matched rows",
            dict(fitted),
            unmatched,
            None,
            0.0,
        ),
        (
            "Butre cells implied",
            dict(fitted),
            {**samples, **gate3.thesis_samples("butre2014", conflicts="implied")},
            None,
            0.0,
        ),
        ("pepsin DH to stated max", dict(fitted), pepsin_to_stated_max(samples), None, 0.0),
    ]
    rows, verdicts = [], []
    for label, params, picked, shares, shift in scenarios:
        scored, _ = gate3.run_evaluations(
            primary,
            picked,
            params,
            resamples=SENSITIVITY_RESAMPLES,
            seed=seed,
            label=label,
            shares=shares,
            dh_shift=shift,
        )
        rows.append(scored)
        result = gate3.verdict(scored)
        verdicts.append(
            {
                "scenario": label,
                "gate3_passes": result["gate3_passes"],
                **{
                    f"{stat}_{key}": (" ".join(value) if isinstance(value, list) else value)
                    for stat in ("g3a", "g3b")
                    for key, value in result[stat].items()
                },
            }
        )
    table = pd.concat(rows, ignore_index=True)
    keep = ["params_set", "evaluation", "statistic", "substrate", "samples", "model"]
    keep += ["complete", "random-cleavage", "diff_complete", "low_complete"]
    keep += ["diff_random-cleavage", "low_random-cleavage", "beats_both_nulls"]
    table = table[keep].rename(columns={"params_set": "scenario"})
    return table, pd.DataFrame(verdicts)


def mean_hist(profiles: list[gate3.Profile], size: int) -> np.ndarray:
    """Mean over samples of the normalised weighted length histogram; the last bin is open."""
    hists = []
    for p in profiles:
        h = np.bincount(np.minimum(p.lengths, size - 1), weights=p.weights, minlength=size)
        hists.append(h / h.sum())
    return np.mean(hists, axis=0)


def mean_p1(profiles: list[gate3.Profile]) -> np.ndarray:
    return np.mean([gate3.residue_frequencies(p)[0] for p in profiles if p.sites], axis=0)


# ---- Figure ------------------------------------------------------------------------------------


def figure(
    evaluations: list[Evaluation],
    samples: Mapping[str, Observed],
    fitted: Mapping[str, EngineParams],
    path: Path,
) -> None:
    """Per primary evaluation: weighted length distribution and P1 residue frequencies,
    observed against the model and both nulls (fitted parameters), averaged over samples."""
    primary = [e for e in evaluations if e.tier == "primary"]
    columns = 4
    rows = int(np.ceil(2 * len(primary) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(5.0 * columns, 3.1 * rows))
    flat = axes.ravel()
    names = ("model", "complete", "random-cleavage")
    for index, evaluation in enumerate(primary):
        results = []
        for sample_id in evaluation.samples:
            sample = samples[sample_id].restricted(evaluation.classes, evaluation.region)
            if sample.dh_percent <= 0:
                continue
            results.append(
                gate3.evaluate_sample(sample, fitted[evaluation.params], comparators=names)
            )
        size = 1 + int(
            max(
                max(r.observed.lengths.max(), *(p.lengths.max() for p in r.simulated.values()))
                for r in results
            )
        )
        size = min(size, 60)
        length_ax, residue_ax = flat[2 * index], flat[2 * index + 1]
        x = np.arange(size)

        peptides = sum(r.observed.peptides for r in results)
        sites = sum(r.observed.sites for r in results)
        length_ax.step(
            x,
            mean_hist([r.observed for r in results], size),
            where="mid",
            lw=2,
            color=COLOURS["observed"],
            label="observed",
        )
        residue_positions = np.arange(len(specificity.RESIDUES))
        residue_ax.bar(
            residue_positions,
            mean_p1([r.observed for r in results]),
            width=0.8,
            color="#d9d9d9",
            edgecolor=COLOURS["observed"],
            lw=1,
            label="observed",
        )
        for name in names:
            profiles = [r.simulated[name] for r in results]
            length_ax.step(
                x, mean_hist(profiles, size), where="mid", lw=1.6, color=COLOURS[name], label=name
            )
            residue_ax.plot(
                residue_positions,
                mean_p1(profiles),
                marker="o",
                ms=4,
                lw=0,
                color=COLOURS[name],
                label=name,
            )
        length_ax.set_title(
            f"{evaluation.id}: lengths ({len(results)} samples, {peptides} peptides)",
            fontsize=9,
        )
        length_ax.set_xlabel("peptide length (residues; last bin open)", fontsize=8)
        length_ax.set_ylabel("weighted share", fontsize=8)
        residue_ax.set_title(f"{evaluation.id}: P1 residues ({sites} observed sites)", fontsize=9)
        residue_ax.set_xticks(residue_positions, list(specificity.RESIDUES), fontsize=7)
        residue_ax.set_xlabel("residue at P1", fontsize=8)
        residue_ax.set_ylabel("site-weighted share", fontsize=8)
        for ax in (length_ax, residue_ax):
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.25, lw=0.5)
            ax.spines[["top", "right"]].set_visible(False)
        if index == 0:
            length_ax.legend(fontsize=7, frameon=False)
            residue_ax.legend(fontsize=7, frameon=False)
    for ax in flat[2 * len(primary) :]:
        ax.set_visible(False)
    fig.suptitle(
        "Gate 3 primary evaluations, fitted parameters: observed against model, complete "
        "digestion and random cleavage (means over each evaluation's samples)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---- What the simulator cannot see ------------------------------------------------------------


def cannot_see(params: EngineParams) -> pd.DataFrame:
    preparations = enzymes.load()
    rows = []
    for name in CANNOT_SEE_SUBSTRATES:
        chains = substrate.build(name)
        shares = substrate.mass_shares(name) or mixture.equal_shares(chains)
        h_tot = mixture.h_tot_mmol_per_g(chains, shares)
        for key in CANNOT_SEE_ENZYMES:
            for dh in CANNOT_SEE_DH:
                spec = digest.DigestSpec(
                    name, key, dh, h_tot, mechanism=gate3.mechanism(params, key)
                )
                result = Engine(params, shares=shares).run(spec, chains, preparations[key])
                frame = result.peptidome
                length = frame["peptide"].str.len().to_numpy()
                umol = frame["umol_per_g_protein"].to_numpy()
                grams = umol * chem.peptide_masses(frame["peptide"])
                short = length < SHORTER_THAN
                live = result.diagnostics[result.diagnostics["status"] != "native"]
                rows.append(
                    {
                        "substrate": name,
                        "enzyme": key,
                        "dh_percent": dh,
                        "h_tot_mmol_per_g": h_tot,
                        "molar_share_below_7": float(umol[short].sum() / umol.sum()),
                        "mass_share_below_7": float(grams[short].sum() / grams.sum()),
                        "molar_share_free_amino_acids": float(umol[length == 1].sum() / umol.sum()),
                        "molar_mean_length": float((length * umol).sum() / umol.sum()),
                        "saturated_chains": int((live["status"] == "saturated").sum()),
                        "chains": len(live),
                    }
                )
    return pd.DataFrame(rows)


PRESET_TOLERANCE = 5e-4  # the preset prints four significant decimals


def preset_check(refits: Mapping[str, gate3fit.FitResult]) -> pd.DataFrame:
    """Every refitted number against the fitted preset of configs/engine.toml."""
    preset = preset_values(parameters.preset("fitted"))
    rows = []
    for name, fit in refits.items():
        for key, value in fit.values.items():
            if key == "allocation_shared" or (name == "blp" and key == "phi"):
                continue  # BLP has no plan in the preset (configs/gate3.toml deviations)
            label = f"{name} {key}"
            found = preset.get(label)
            rows.append(
                {
                    "parameter": label,
                    "refit": value,
                    "preset": found,
                    "agrees": found is not None and abs(found - value) <= PRESET_TOLERANCE,
                }
            )
    return pd.DataFrame(rows)


def preset_values(params: EngineParams) -> dict[str, float]:
    """The fitted numbers of a preset, keyed as the refit reports them, for comparison."""
    out: dict[str, float] = {}
    for key, short in (
        ("S01.271", "blp"),
        ("neutrase/bacillolysin", "neutrase"),
        ("alcalase/subtilisin Carlsberg", "alcalase"),
    ):
        model = params.models.get(key)
        if model is None or not hasattr(model, "factors"):
            continue
        for position, column in model.factors.items():
            for residue, value in column.items():
                out[f"{short} {position}:{residue}"] = float(value)
    for stage in params.plans.get("alcalase", ()):
        if stage.shares:
            out["alcalase share"] = float(stage.shares[gate3fit.GLU])
    for stage in params.plans.get("pepsin", ()):
        if stage.intact_fraction is not None:
            out["pepsin phi"] = float(stage.intact_fraction)
    return out
