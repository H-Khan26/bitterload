"""Gate 3: simulated digests against measured peptidomes, with nulls, controls and a bootstrap.

configs/gate3.toml fixes the statistics, comparators, bootstrap, pass rule, conventions and
evaluations; this module implements them.

Observed side. Every sample becomes a table of peptides placed on the mature chains of its
substrate: chain, start, end (0-based, end exclusive), weight (MS1 intensity for potato, uM for
the molar sets) and whether each end is an enzyme cut (not a chain terminus, protein terminus or
processing site). Potato rows come from data/processed/peptidomes (leading protein in the
substrate config, peptide inside one mature chain); molar rows from data/curated (quantified
values, false positives dropped).

Simulated side. The engine's exact positional populations (Engine.solve) or, for the
length-matched control, its sampled molecules, as the same table with weight = expected copies
per molecule x umol of the chain per gram. Both sides go through `profile`: keep the peptides in
the dataset's detectable or quantifiable window, then weight each distinct cut site by the
peptides that end at it.

Statistics. G3a: mean over P1 and P1' of the Jensen-Shannon divergence (base 2) between
site-weighted residue frequencies. G3b: Wasserstein-1 distance between weighted length
distributions. Per evaluation the per-sample values are averaged; the bootstrap resamples the
observed sites (G3a) or peptides (G3b) of every sample, with the same resample applied to every
comparator, and reports comparator minus model.
"""

from __future__ import annotations

import math
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from bitterload import (
    chem,
    enzymes,
    nulls,
    parameters,
    paths,
    peptidome,
    specificity,
    substrate,
    thesis,
)
from bitterload.digest import DigestSpec
from bitterload.engine import Engine, _arrays
from bitterload.enzymes import Preparation
from bitterload.parameters import EngineParams, Stage
from bitterload.ruledigest import chain_rng
from bitterload.substrate import Chain

CONFIG = paths.CONFIGS / "gate3.toml"
POTATO = "pxd034139"
POTATO_SUBSTRATE = "potato"
COMPARATORS = ("model", "complete", "random-cleavage", "shuffled-substrate", "length-matched")
NULLS = ("complete", "random-cleavage")
CONTROLS = ("shuffled-substrate", "length-matched")
CODES = {residue: index for index, residue in enumerate(specificity.RESIDUES)}
ALPHABET = len(specificity.RESIDUES)
THESIS_SUBSTRATE = {
    "alpha-lactalbumin": "alpha-lactalbumin",
    "beta-lactoglobulin": "beta-lactoglobulin",
    "beta-casein": "beta-casein",
}
THESIS_ENZYME = {
    "butre2014": "blp",
    "vreeke2023-pepsin": "pepsin",
    "vreeke2022-trypsin": "trypsin",
    "vreeke2023-chymotrypsin": "chymotrypsin",
}
BUTRE_SUBSTRATE = "whey"
BUTRE_PROTEIN = "beta-lactoglobulin"
# The three Annex 4 cells flagged as thesis conflicts and the values ch6 Table 1 and ch4 Fig. 7A
# imply for them (data/curated/butre2014/peptides.csv flags; configs/gate3.toml conventions).
BUTRE_CONFLICTS = {
    ("wpi1_ph7_dh4.5", "[1-162]"): 15.0,
    ("wpi1_ph8_dh4.5", "[1-45]"): 7.0,
    ("wpi1_ph8_dh6", "[1-45]"): 3.3,
}
FALSE_POSITIVE = "FALSE POSITIVE"
MC_REPLICATES = {"mixture": 1000, "single": 5000}


def load_config() -> dict[str, Any]:
    return tomllib.loads(CONFIG.read_text())


# ---- Observed samples -------------------------------------------------------------------------


@dataclass(frozen=True)
class Window:
    """The peptides a dataset can see: length bounds (None: the chain's full length), optional
    monoisotopic mass bounds with carbamidomethyl C, optional 1-based mature region."""

    min_length: int
    max_length: int | None = None
    min_mass_da: float | None = None
    max_mass_da: float | None = None
    region: tuple[int, int] | None = None


@dataclass
class Observed:
    sample_id: str
    dataset: str
    series: str
    enzyme: str  # preparation key, or "blp"
    substrate: str  # substrate config the digest runs on
    dh_percent: float
    h_tot: float  # mmol/g behind dh_percent
    dh_status: str  # "stated" or "derived"
    chains: list[Chain]  # the chains the comparison covers
    frame: pd.DataFrame  # chain_id, start, end, weight, seq_key, n_cut, c_cut
    sequences: dict[str, str]  # seq_key -> sequence the residues are read from
    window: Window
    dose_percent: float | None = None
    time_s: float | None = None
    intact_c0_um: float | None = None
    analysed_g_per_l: float | None = None
    stated_dh_max: float | None = None

    def restricted(self, classes: str | None, region: tuple[int, int] | None) -> Observed:
        """The sample with only the chains of some protein classes, or a mature region."""
        chains = self.chains
        if classes:
            chains = [c for c in chains if class_selected(c.protein_class, classes)]
        frame = self.frame[self.frame["chain_id"].isin({c.chain_id for c in chains})]
        window = replace(self.window, region=region) if region else self.window
        return replace(self, chains=chains, frame=frame, window=window)


def class_selected(protein_class: str, selector: str) -> bool:
    """'patatin' keeps that class; 'not patatin' keeps every other."""
    if selector.startswith("not "):
        return protein_class != selector.removeprefix("not ")
    return protein_class == selector


def potato_samples(*, matched: bool = True) -> dict[str, Observed]:
    """Each PXD034139 sample on the potato substrate's mature chains."""
    config = peptidome.load_config(POTATO)
    limits = peptidome.detectable(config)
    window = Window(limits.min_length, limits.max_length, limits.min_mass_da, limits.max_mass_da)
    frame = peptidome.read(POTATO)
    frame = frame[frame["leading_protein_in_substrate"]]
    if not matched:
        frame = frame[frame["identification_type"] == peptidome.MSMS]
    chains = substrate.build(POTATO_SUBSTRATE)
    placed = []
    for chain in chains:
        rows = frame[
            (frame["leading_protein"] == chain.accession)
            & (frame["start"] >= chain.start)
            & (frame["end"] <= chain.end)
        ]
        start = rows["start"].to_numpy() - chain.start
        end = rows["end"].to_numpy() - chain.start + 1
        placed.append(
            pd.DataFrame(
                {
                    "sample": rows["sample"].to_numpy(),
                    "chain_id": chain.chain_id,
                    "start": start,
                    "end": end,
                    "weight": rows["intensity"].to_numpy(dtype=float),
                    "seq_key": chain.chain_id,
                    "n_cut": (start > 0)
                    & ~rows["n_term_is_protein_terminus"].to_numpy()
                    & ~rows["n_term_is_processing_site"].to_numpy(),
                    "c_cut": (end < chain.length)
                    & ~rows["c_term_is_protein_terminus"].to_numpy()
                    & ~rows["c_term_is_processing_site"].to_numpy(),
                }
            )
        )
    table = pd.concat(placed, ignore_index=True)
    sequences = {c.chain_id: c.sequence for c in chains}
    h_tot = float(config["dh"]["h_tot_mmol_per_g"])
    out = {}
    for entry in peptidome.samples(config):
        out[entry.sample] = Observed(
            sample_id=entry.sample,
            dataset=POTATO,
            series=f"{entry.enzyme}-{entry.dose_percent:g}",
            enzyme=entry.enzyme,
            substrate=POTATO_SUBSTRATE,
            dh_percent=entry.dh_percent,
            h_tot=h_tot,
            dh_status="stated",
            chains=chains,
            frame=table[table["sample"] == entry.sample].drop(columns="sample"),
            sequences=sequences,
            window=window,
            dose_percent=entry.dose_percent,
        )
    return out


def _protein_chain(protein: str, accession: str, substrate_name: str) -> Chain:
    found = [c for c in substrate.build(substrate_name) if c.accession == accession]
    if len(found) != 1:
        raise ValueError(f"{substrate_name}: expected one chain of {accession} ({protein})")
    return found[0]


def quantifiable_problems(dataset: str, peptides: pd.DataFrame, entry: Mapping[str, Any]) -> str:
    length = peptides["end"] - peptides["start"] + 1
    if int(length.min()) != int(entry["min_length"]):
        return f"{dataset}: shortest quantified peptide {int(length.min())}, config {entry}"
    return ""


def thesis_samples(dataset: str, *, conflicts: str = "printed") -> dict[str, Observed]:
    """Each sample of a curated molar set, with its DH stated or derived (configs/gate3.toml).

    conflicts "printed" keeps the Butre cells flagged as thesis conflicts as printed; "implied"
    replaces them with the values the other thesis tables imply.
    """
    quantifiable = load_config()["quantifiable"][dataset]
    conditions = thesis.load(dataset, "conditions").set_index("sample_id")
    peptides = thesis.load(dataset, "peptides")
    proteins = thesis.load(dataset, "proteins")
    quality = thesis.load(dataset, "quality")
    values = peptides[peptides["status"] == "quantified"].copy()
    values = values[~values["flags"].fillna("").str.contains(FALSE_POSITIVE)]
    problem = quantifiable_problems(dataset, values, quantifiable)
    if problem:
        raise ValueError(problem)
    if conflicts == "implied":
        for (conflict_sample, label), value in BUTRE_CONFLICTS.items():
            hit = (values["sample_id"] == conflict_sample) & (values["label"] == label)
            values.loc[hit, "concentration_um"] = value
    if dataset == "butre2014":
        values = values[values["protein"] == BUTRE_PROTEIN]

    sequences: dict[str, str] = {}
    for row in proteins.itertuples():
        sequences[f"{row.protein}|{row.variant}"] = str(row.sequence)
        if bool(row.default_variant):
            sequences[f"{row.protein}|"] = str(row.sequence)
    accession = dict(zip(proteins["protein"], proteins["accession"], strict=False))
    quality_value = {
        (str(scope), str(quantity)): float(value)
        for scope, quantity, value in zip(
            quality["scope"], quality["quantity"], quality["value"], strict=True
        )
    }

    out: dict[str, Observed] = {}
    for sample_id, rows in values.groupby("sample_id", sort=False):
        condition = conditions.loc[sample_id]
        protein = str(rows["protein"].iloc[0])
        if rows["protein"].nunique() != 1:
            raise ValueError(f"{dataset}/{sample_id}: more than one protein")
        substrate_name = BUTRE_SUBSTRATE if dataset == "butre2014" else THESIS_SUBSTRATE[protein]
        chain = _protein_chain(protein, accession[protein], substrate_name)
        if sequences[f"{protein}|"] != chain.sequence:
            raise ValueError(f"{dataset}: {protein} default variant differs from the substrate")
        variant = rows["variant"].fillna("").astype(str)
        start = rows["start"].to_numpy() - 1
        end = rows["end"].to_numpy()
        frame = pd.DataFrame(
            {
                "chain_id": chain.chain_id,
                "start": start,
                "end": end,
                "weight": rows["concentration_um"].to_numpy(dtype=float),
                "seq_key": (protein + "|" + variant).to_numpy(),
                "n_cut": start > 0,
                "c_cut": end < chain.length,
            }
        )
        c0 = condition["injected_c0_um"]
        c0 = None if pd.isna(c0) else float(c0)
        series = str(condition["series_id"])
        dh, h_tot, status = condition["dh_percent"], condition["h_tot_mmol_per_g"], "stated"
        if pd.isna(dh):
            status = "derived"
            h_tot = chem.bonds_per_gram(chain.sequence)
            dh = 100.0 * derived_bond_fraction(frame, chain.length, c0, dataset)
        intact_c0 = c0
        if dataset == "butre2014":
            mg = quality_value.get((series, "intact_beta_lg_mg_per_l_dh0"))
            intact_c0 = None if mg is None else chem.micromolar(mg, chain.sequence)
        stated_max = quality_value.get(
            (series, "dh_stat_max_percent"), quality_value.get((series, "dh_max_percent"))
        )
        analysed = condition["analysed_g_per_l"]
        max_length = int(quantifiable["max_length"]) or chain.length
        out[str(sample_id)] = Observed(
            sample_id=str(sample_id),
            dataset=dataset,
            series=series,
            enzyme=THESIS_ENZYME[dataset],
            substrate=substrate_name,
            dh_percent=float(dh),
            h_tot=float(h_tot),
            dh_status=status,
            chains=[chain],
            frame=frame,
            sequences=sequences,
            window=Window(int(quantifiable["min_length"]), max_length),
            time_s=None if pd.isna(condition["time_s"]) else float(condition["time_s"]),
            intact_c0_um=intact_c0,
            analysed_g_per_l=None if pd.isna(analysed) else float(analysed),
            stated_dh_max=stated_max,
        )
    return out


def derived_bond_fraction(
    frame: pd.DataFrame, length: int, c0: float | None, dataset: str
) -> float:
    """Bond fraction implied by the measured peptides (configs/gate3.toml conventions).

    With a starting concentration: (summed uM - C0) / (C0 x bonds). Without a usable one
    (chymotrypsin, shape only): (length x summed uM / summed residue uM - 1) / bonds.
    """
    total = float(frame["weight"].sum())
    if dataset == "vreeke2023-chymotrypsin" or c0 is None:
        residues = float((frame["weight"] * (frame["end"] - frame["start"])).sum())
        return (length * total / residues - 1.0) / (length - 1)
    return (total - c0) / (c0 * (length - 1))


def all_samples(*, matched: bool = True, conflicts: str = "printed") -> dict[str, Observed]:
    out = dict(potato_samples(matched=matched))
    for dataset in thesis.DATASETS:
        out.update(thesis_samples(dataset, conflicts=conflicts))
    return out


# ---- Profiles: what a statistic sees ----------------------------------------------------------


@dataclass(frozen=True)
class Profile:
    """Peptides in a window and the distinct cut sites they end at.

    Peptides with the same chain and positions are merged (observed variants A and B). A site
    is (chain, bond, P1, P1'), bond b joining chain residues b and b + 1.
    """

    lengths: np.ndarray
    weights: np.ndarray
    site_chain: np.ndarray
    site_bond: np.ndarray
    p1: np.ndarray
    p1_prime: np.ndarray
    site_weights: np.ndarray

    @property
    def sites(self) -> int:
        return len(self.site_weights)

    @property
    def peptides(self) -> int:
        return len(self.weights)


def _window_mask(frame: pd.DataFrame, window: Window, chains: Mapping[str, Chain]) -> np.ndarray:
    start = frame["start"].to_numpy()
    end = frame["end"].to_numpy()
    length = end - start
    keep = length >= window.min_length
    if window.max_length is not None:
        keep &= length <= window.max_length
    if window.region is not None:
        low, high = window.region
        keep &= (start >= low - 1) & (end <= high)
    if window.min_mass_da is not None or window.max_mass_da is not None:
        mass = np.zeros(len(frame))
        chain_ids = frame["chain_id"].to_numpy()
        for chain_id in np.unique(chain_ids):
            on = chain_ids == chain_id
            prefix = _mass_prefix(chains[chain_id].sequence)
            mass[on] = prefix[end[on]] - prefix[start[on]] + chem.WATER_MASS[0]
        if window.min_mass_da is not None:
            keep &= mass >= window.min_mass_da - peptidome.MASS_TOLERANCE_DA
        if window.max_mass_da is not None:
            keep &= mass <= window.max_mass_da + peptidome.MASS_TOLERANCE_DA
    return np.asarray(keep, dtype=bool)


def _mass_prefix(sequence: str) -> np.ndarray:
    """Cumulative monoisotopic residue mass with every C carbamidomethylated, as MaxQuant has it."""
    masses = np.array(
        [
            chem.RESIDUE_MASS[r][0] + (peptidome.CARBAMIDOMETHYL_DA if r == "C" else 0.0)
            for r in sequence
        ]
    )
    return np.concatenate([[0.0], np.cumsum(masses)])


def profile(
    frame: pd.DataFrame,
    sequences: Mapping[str, str],
    chains: Iterable[Chain],
    window: Window,
) -> Profile:
    """Window the peptides, merge equal positions, and weight every cut site by its peptides."""
    by_id = {c.chain_id: c for c in chains}
    frame = frame[frame["chain_id"].isin(set(by_id))]
    frame = frame[_window_mask(frame, window, by_id)]
    chain_ids = list(by_id)
    index = {cid: i for i, cid in enumerate(chain_ids)}
    chain_index = frame["chain_id"].map(index).to_numpy(dtype=np.int64)
    start = frame["start"].to_numpy(dtype=np.int64)
    end = frame["end"].to_numpy(dtype=np.int64)
    weight = frame["weight"].to_numpy(dtype=float)

    width = max((c.length for c in by_id.values()), default=1) + 1
    key = chain_index * width * width + start * width + end
    unique, inverse = np.unique(key, return_inverse=True)
    merged = np.bincount(inverse, weights=weight, minlength=len(unique))
    lengths = (unique % width) - (unique // width) % width

    n_cut = frame["n_cut"].to_numpy(dtype=bool)
    c_cut = frame["c_cut"].to_numpy(dtype=bool)
    seq_keys = frame["seq_key"].to_numpy()
    end_chain = np.concatenate([chain_index[n_cut], chain_index[c_cut]])
    end_bond = np.concatenate([start[n_cut] - 1, end[c_cut] - 1])
    end_weight = np.concatenate([weight[n_cut], weight[c_cut]])
    end_seq = np.concatenate([seq_keys[n_cut], seq_keys[c_cut]])
    p1 = np.full(len(end_bond), -1, dtype=np.int64)
    p1_prime = np.full(len(end_bond), -1, dtype=np.int64)
    for seq_key in np.unique(end_seq) if len(end_seq) else []:
        on = end_seq == seq_key
        codes = _encode(sequences[seq_key])
        p1[on] = codes[end_bond[on]]
        p1_prime[on] = codes[end_bond[on] + 1]
    site_key = ((end_chain * width + end_bond) * (ALPHABET + 1) + p1 + 1) * (ALPHABET + 1) + (
        p1_prime + 1
    )
    sites, site_inverse = np.unique(site_key, return_inverse=True)
    site_weight = np.bincount(site_inverse, weights=end_weight, minlength=len(sites))
    site_p1_prime = sites % (ALPHABET + 1) - 1
    rest = sites // (ALPHABET + 1)
    site_p1 = rest % (ALPHABET + 1) - 1
    rest //= ALPHABET + 1
    return Profile(
        lengths=lengths.astype(np.int64),
        weights=merged,
        site_chain=np.asarray(chain_ids, dtype=object)[rest // width]
        if len(sites)
        else np.zeros(0, dtype=object),
        site_bond=(rest % width).astype(np.int64),
        p1=site_p1.astype(np.int64),
        p1_prime=site_p1_prime.astype(np.int64),
        site_weights=site_weight,
    )


_CODE_CACHE: dict[str, np.ndarray] = {}


def _encode(sequence: str) -> np.ndarray:
    """Residue codes into specificity.RESIDUES; -1 for anything non-canonical."""
    found = _CODE_CACHE.get(sequence)
    if found is None:
        found = np.array([CODES.get(r, -1) for r in sequence], dtype=np.int64)
        if len(_CODE_CACHE) > 4096:
            _CODE_CACHE.clear()
        _CODE_CACHE[sequence] = found
    return found


# ---- Statistics -------------------------------------------------------------------------------


def residue_frequencies(profile_: Profile) -> tuple[np.ndarray, np.ndarray]:
    """Site-weighted residue frequencies at P1 and P1' (canonical residues only)."""
    out = []
    for codes in (profile_.p1, profile_.p1_prime):
        ok = codes >= 0
        counts = np.bincount(codes[ok], weights=profile_.site_weights[ok], minlength=ALPHABET)
        out.append(counts / counts.sum() if counts.sum() > 0 else counts)
    return out[0], out[1]


def jsd_rows(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Jensen-Shannon divergence (base 2) of each row of p against the distribution q."""
    p = np.atleast_2d(p)
    p = p / p.sum(axis=1, keepdims=True)
    q = q / q.sum()
    m = 0.5 * (p + q[None, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        left = np.where(p > 0, p * np.log2(p / m), 0.0).sum(axis=1)
        right = np.where(q[None, :] > 0, q[None, :] * np.log2(q[None, :] / m), 0.0).sum(axis=1)
    return 0.5 * (left + right)


def length_histogram(profile_: Profile, size: int) -> np.ndarray:
    counts = np.bincount(profile_.lengths, weights=profile_.weights, minlength=size)[:size]
    return counts / counts.sum() if counts.sum() > 0 else counts


def w1_rows(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Wasserstein-1 distance on integer lengths of each row of p against q."""
    p = np.atleast_2d(p)
    p = p / p.sum(axis=1, keepdims=True)
    q = q / q.sum()
    return np.abs(np.cumsum(p, axis=1) - np.cumsum(q)[None, :]).sum(axis=1)


def g3a(observed: Profile, simulated: Profile) -> float:
    if not observed.sites or not simulated.sites:
        return math.nan
    o1, o2 = residue_frequencies(observed)
    s1, s2 = residue_frequencies(simulated)
    return float(0.5 * (jsd_rows(o1, s1)[0] + jsd_rows(o2, s2)[0]))


def g3b(observed: Profile, simulated: Profile) -> float:
    if not observed.peptides or not simulated.peptides:
        return math.nan
    size = int(max(observed.lengths.max(), simulated.lengths.max())) + 1
    return float(w1_rows(length_histogram(observed, size), length_histogram(simulated, size))[0])


def site_jsd(observed: Profile, simulated: Profile) -> float:
    """JSD between observed and simulated weight distributions over distinct (chain, bond)."""
    keys_o = (
        pd.Series(observed.site_weights).groupby([observed.site_chain, observed.site_bond]).sum()
    )
    keys_s = (
        pd.Series(simulated.site_weights).groupby([simulated.site_chain, simulated.site_bond]).sum()
    )
    union = keys_o.index.union(keys_s.index)
    o = keys_o.reindex(union, fill_value=0.0).to_numpy()
    s = keys_s.reindex(union, fill_value=0.0).to_numpy()
    if o.sum() <= 0 or s.sum() <= 0:
        return math.nan
    return float(jsd_rows(o, s)[0])


# ---- Simulation -------------------------------------------------------------------------------


@dataclass
class Simulated:
    frame: pd.DataFrame  # chain_id, start, end, weight (copies x umol/g), seq_key, n_cut, c_cut
    chains: list[Chain]  # the digested chains (shuffled for the shuffled control)
    site_cuts: dict[str, np.ndarray] = field(default_factory=dict)  # model only
    intact: dict[str, float] = field(default_factory=dict)  # chain -> intact copies per molecule
    umol: dict[str, float] = field(default_factory=dict)


def blp_preparation() -> Preparation:
    """Butre's BLP: the glutamyl endopeptidase BL of Alcalase as a preparation of its own."""
    component = next(c for c in enzymes.load()["alcalase"].components if c.merops_id == "S01.271")
    return Preparation(
        key="blp",
        label="Bacillus licheniformis glutamyl endopeptidase (BLP)",
        model_class="a",
        aliases=(),
        note="built in code for Gate 3 (configs/gate3.toml conventions.preparation_blp)",
        components=(component,),
    )


def preparation(key: str) -> Preparation:
    return blp_preparation() if key == "blp" else enzymes.load()[key]


def mechanism(params: EngineParams, key: str) -> str:
    phis = [
        params.intact_fraction if s.intact_fraction is None else s.intact_fraction
        for s in params.plan(key)
        if s.kind == "endo"
    ]
    return "zipper" if any(phi > 0 for phi in phis) else "one-by-one"


def simulate(
    sample: Observed,
    params: EngineParams,
    comparator: str,
    *,
    shares: Mapping[str, float] | None = None,
    dh_percent: float | None = None,
) -> Simulated:
    """One comparator's positional digest of the sample's substrate at its DH."""
    prep = preparation(sample.enzyme)
    chains = substrate.build(sample.substrate)
    shares = shares if shares is not None else substrate.mass_shares(sample.substrate)
    single = len(chains) == 1
    spec = DigestSpec(
        sample.substrate,
        prep.key,
        sample.dh_percent if dh_percent is None else dh_percent,
        sample.h_tot,
        mechanism=mechanism(params, prep.key),
        replicates=MC_REPLICATES["single" if single else "mixture"],
        seed=0,
    )
    digested = chains
    if comparator == "model":
        engine = Engine(params, shares=shares)
    elif comparator == "complete":
        engine = nulls.complete(params, shares)
        spec = replace(spec, mechanism="one-by-one")
    elif comparator == "random-cleavage":
        engine = Engine(nulls.random_params(params, prep), shares=shares)
        spec = replace(spec, mechanism="one-by-one")
    elif comparator == "shuffled-substrate":
        engine = Engine(params, shares=shares)
        digested = nulls.shuffled(chains, 0)
    elif comparator == "length-matched":
        engine = nulls.length_matched(params, shares)
    else:
        raise ValueError(f"no comparator '{comparator}'")
    solved = engine.solve(spec, digested, prep)
    populations = solved.populations
    if comparator == "length-matched":
        for w in solved.work:
            if w.active:
                populations[w.chain.chain_id], _ = engine.sample_chain(
                    w, solved.exo_plans, spec.replicates, chain_rng(spec.seed, w.chain.chain_id)
                )
    wanted = {c.chain_id for c in sample.chains}
    parts = []
    out = Simulated(frame=pd.DataFrame(), chains=digested)
    for w in solved.work:
        cid = w.chain.chain_id
        out.umol[cid] = w.umol
        if cid not in wanted or not w.active:
            continue
        starts, ends, copies = _arrays(populations[cid])
        out.intact[cid] = float(populations[cid].get((0, w.chain.length), 0.0))
        if comparator == "model":
            out.site_cuts[cid] = engine.site_cuts(w)
        parts.append(
            pd.DataFrame(
                {
                    "chain_id": cid,
                    "start": starts,
                    "end": ends,
                    "weight": copies * w.umol,
                    "seq_key": cid,
                    "n_cut": starts > 0,
                    "c_cut": ends < w.chain.length,
                }
            )
        )
    out.frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return out


def simulated_profile(sample: Observed, sim: Simulated) -> Profile:
    sequences = {c.chain_id: c.sequence for c in sim.chains}
    return profile(sim.frame, sequences, sample.chains, sample.window)


def observed_profile(sample: Observed) -> Profile:
    return profile(sample.frame, sample.sequences, sample.chains, sample.window)


def site_rank(sample: Observed, sim: Simulated, observed: Profile) -> float:
    """Spearman over every bond of the compared chains: expected cuts against observed weight."""
    predicted, seen = [], []
    weights = (
        pd.Series(observed.site_weights).groupby([observed.site_chain, observed.site_bond]).sum()
    )
    for chain in sample.chains:
        cuts = sim.site_cuts.get(chain.chain_id)
        if cuts is None:
            continue
        bonds = np.arange(len(cuts))
        if sample.window.region is not None:
            low, high = sample.window.region
            bonds = bonds[(bonds >= low - 1) & (bonds < high - 1)]
        observed_w = np.zeros(len(bonds))
        if chain.chain_id in weights.index.get_level_values(0):
            on = weights.loc[chain.chain_id]
            lookup = dict(zip(on.index.to_numpy(), on.to_numpy(), strict=True))
            observed_w = np.array([lookup.get(int(b), 0.0) for b in bonds])
        predicted.append(cuts[bonds])
        seen.append(observed_w)
    if not predicted:
        return math.nan
    x, y = np.concatenate(predicted), np.concatenate(seen)
    if np.all(y == y[0]) or np.all(x == x[0]):
        return math.nan
    return float(scipy_stats.spearmanr(x, y).statistic)


# ---- Bootstrap --------------------------------------------------------------------------------


def _resample_counts(n: int, resamples: int, rng: np.random.Generator) -> np.ndarray:
    return rng.multinomial(n, np.full(n, 1.0 / n), size=resamples).astype(float)


def bootstrap_g3a(
    observed: Profile, simulated: Mapping[str, Profile], counts: np.ndarray
) -> dict[str, np.ndarray]:
    """Per comparator, G3a over the resampled observed sites (rows of counts)."""
    n = observed.sites
    rows = np.arange(n)
    frequencies = []
    for codes in (observed.p1, observed.p1_prime):
        design = np.zeros((n, ALPHABET))
        ok = codes >= 0
        design[rows[ok], codes[ok]] = observed.site_weights[ok]
        frequencies.append(counts @ design)
    out = {}
    for name, sim in simulated.items():
        if not sim.sites:
            out[name] = np.full(len(counts), np.nan)
            continue
        s1, s2 = residue_frequencies(sim)
        out[name] = 0.5 * (jsd_rows(frequencies[0], s1) + jsd_rows(frequencies[1], s2))
    return out


def bootstrap_g3b(
    observed: Profile, simulated: Mapping[str, Profile], counts: np.ndarray
) -> dict[str, np.ndarray]:
    """Per comparator, G3b over the resampled observed peptides (rows of counts)."""
    longest = [s.lengths.max() for s in simulated.values() if s.peptides]
    size = int(max([observed.lengths.max(), *longest])) + 1
    design = np.zeros((observed.peptides, size))
    design[np.arange(observed.peptides), observed.lengths] = observed.weights
    histograms = counts @ design
    out = {}
    for name, sim in simulated.items():
        if not sim.peptides:
            out[name] = np.full(len(counts), np.nan)
            continue
        out[name] = w1_rows(histograms, length_histogram(sim, size))
    return out


# ---- Evaluations ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Evaluation:
    id: str
    tier: str
    enzyme: str
    dataset: str
    samples: tuple[str, ...]
    substrate: str
    statistics: tuple[str, ...]
    params: str
    held_out: str
    classes: str | None = None
    region: tuple[int, int] | None = None


def expand(entries: list[dict[str, Any]], samples: Mapping[str, Observed]) -> list[Evaluation]:
    """Evaluations from the config: selectors resolved against the samples that exist.

    Tokens: a sample id; "series:<id>" (each series token is an evaluation of its own);
    "series:each" (one evaluation per series of the dataset); "dose:<x>" (samples of that dose,
    combined). enzyme "each" makes one evaluation per enzyme of the selected samples.
    """
    out = []
    for entry in entries:
        in_set = {k: s for k, s in samples.items() if s.dataset == entry["dataset"]}
        tokens = str(entry["samples"]).split()
        groups: list[tuple[str, list[str]]] = []
        series_tokens = [t for t in tokens if t.startswith("series:")]
        if series_tokens:
            for token in series_tokens:
                name = token.removeprefix("series:")
                if name == "each":
                    for series in sorted({s.series for s in in_set.values()}):
                        ids = [k for k, s in in_set.items() if s.series == series]
                        groups.append((f"{entry['id']}-{series}", ids))
                else:
                    ids = [k for k, s in in_set.items() if s.series == name]
                    label = entry["id"] if len(series_tokens) == 1 else f"{entry['id']}-{name}"
                    groups.append((label, ids))
        else:
            doses = {float(t.removeprefix("dose:")) for t in tokens if t.startswith("dose:")}
            ids = [t for t in tokens if not t.startswith("dose:")]
            ids += [k for k, s in in_set.items() if s.dose_percent in doses]
            groups.append((entry["id"], ids))
        for label, ids in groups:
            missing = [i for i in ids if i not in samples]
            if missing:
                raise ValueError(f"evaluation {label}: unknown samples {missing}")
            enzyme_keys = (
                sorted({samples[i].enzyme for i in ids})
                if entry["enzyme"] == "each"
                else [entry["enzyme"]]
            )
            for key in enzyme_keys:
                picked = tuple(i for i in ids if samples[i].enzyme == key)
                subst = entry["substrate"]
                if subst == "each":
                    subst = samples[picked[0]].substrate
                out.append(
                    Evaluation(
                        id=label if entry["enzyme"] != "each" else f"{label}-{key}",
                        tier=entry["tier"],
                        enzyme=key,
                        dataset=entry["dataset"],
                        samples=picked,
                        substrate=subst,
                        statistics=tuple(entry["statistics"]),
                        params=entry["params"],
                        held_out=entry["held_out"],
                        classes=entry.get("classes"),
                        region=(
                            (int(entry["region"][0]), int(entry["region"][1]))
                            if entry.get("region")
                            else None
                        ),
                    )
                )
    return out


def no_exo(params: EngineParams) -> EngineParams:
    """params with Flavourzyme's exo stage removed: its endo stage takes the whole DH."""
    stage = Stage(
        kind="endo",
        dh_share=1.0,
        status="assumed",
        source="Gate 3 secondary: Flavourzyme endo stage alone",
    )
    return replace(params, plans={**params.plans, "flavourzyme": (stage,)})


def unfitted_params() -> dict[str, EngineParams]:
    """Every params name of the evaluations, all at the unfitted phase3 preset."""
    base = parameters.preset("phase3")
    names = {e["params"] for e in load_config()["evaluations"]}
    out = {name: base for name in names}
    out["phase3-no-exo"] = no_exo(base)
    return out


@dataclass
class SampleResult:
    observed: Profile
    simulated: dict[str, Profile]
    site_rank: float
    intact_observed: float | None
    intact_simulated: float | None
    dh_percent: float


def evaluate_sample(
    sample: Observed,
    params: EngineParams,
    *,
    comparators: Iterable[str] = COMPARATORS,
    shares: Mapping[str, float] | None = None,
    dh_percent: float | None = None,
    cache: dict[tuple[Any, ...], Simulated] | None = None,
    cache_key: Any = None,
) -> SampleResult:
    observed = observed_profile(sample)
    simulated: dict[str, Profile] = {}
    rank = math.nan
    intact_sim = None
    for name in comparators:
        key = (sample.sample_id, name, cache_key, dh_percent, _shares_key(shares))
        sim = cache.get(key) if cache is not None and cache_key is not None else None
        if sim is None:
            sim = simulate(sample, params, name, shares=shares, dh_percent=dh_percent)
            if cache is not None and cache_key is not None:
                cache[key] = sim
        simulated[name] = simulated_profile(sample, sim)
        if name == "model":
            rank = site_rank(sample, sim, observed)
            if len(sample.chains) == 1:
                intact_sim = sim.intact.get(sample.chains[0].chain_id, 0.0)
    return SampleResult(
        observed=observed,
        simulated=simulated,
        site_rank=rank,
        intact_observed=intact_fraction(sample),
        intact_simulated=intact_sim,
        dh_percent=sample.dh_percent if dh_percent is None else dh_percent,
    )


def _shares_key(shares: Mapping[str, float] | None) -> Any:
    return None if shares is None else tuple(sorted(shares.items()))


def intact_fraction(sample: Observed) -> float | None:
    """Observed intact protein over its starting concentration (molar sets with intact rows)."""
    if sample.dataset == POTATO or sample.intact_c0_um is None or len(sample.chains) != 1:
        return None
    chain = sample.chains[0]
    frame = sample.frame
    intact = frame[(frame["start"] == 0) & (frame["end"] == chain.length)]["weight"].sum()
    return float(intact) / sample.intact_c0_um


def score(
    evaluation: Evaluation,
    results: list[SampleResult],
    *,
    resamples: int,
    seed: int,
) -> list[dict[str, Any]]:
    """One row per statistic: point values, and per comparator the bootstrap difference."""
    rows = []
    rng = np.random.default_rng([seed, *[ord(c) for c in evaluation.id]])
    for statistic in evaluation.statistics:
        units = [r.observed.sites if statistic == "g3a" else r.observed.peptides for r in results]
        usable = [r for r, n in zip(results, units, strict=True) if n > 0]
        names = list(results[0].simulated) if results else []
        point = {
            name: float(
                np.nanmean(
                    [
                        (g3a if statistic == "g3a" else g3b)(r.observed, r.simulated[name])
                        for r in usable
                    ]
                )
            )
            if usable
            else math.nan
            for name in names
        }
        draws = {name: np.zeros(resamples) for name in names}
        for r in usable:
            n = r.observed.sites if statistic == "g3a" else r.observed.peptides
            counts = _resample_counts(n, resamples, rng)
            boot = (bootstrap_g3a if statistic == "g3a" else bootstrap_g3b)(
                r.observed, r.simulated, counts
            )
            for name in names:
                draws[name] += boot[name] / len(usable)
        row: dict[str, Any] = {
            "evaluation": evaluation.id,
            "tier": evaluation.tier,
            "statistic": statistic,
            "enzyme": evaluation.enzyme,
            "dataset": evaluation.dataset,
            "substrate": evaluation.substrate,
            "params": evaluation.params,
            "held_out": evaluation.held_out,
            "classes": evaluation.classes or "",
            "samples": len(usable),
            "sample_ids": " ".join(evaluation.samples),
            "observed_units": int(sum(n for n in units if n > 0)),
            "dh_percent": " ".join(f"{r.dh_percent:.2f}" for r in usable),
        }
        for name in names:
            row[name] = point[name]
        for name in names:
            if name == "model":
                continue
            difference = draws[name] - draws["model"]
            low, high = np.nanpercentile(difference, [2.5, 97.5]) if usable else (math.nan,) * 2
            row[f"diff_{name}"] = point[name] - point["model"]
            row[f"low_{name}"] = float(low)
            row[f"high_{name}"] = float(high)
            row[f"beats_{name}"] = bool(low > 0)
        row["beats_both_nulls"] = all(row.get(f"beats_{n}", False) for n in NULLS)
        ranks = [r.site_rank for r in results if not math.isnan(r.site_rank)]
        row["site_rank"] = float(np.mean(ranks)) if ranks else math.nan
        rows.append(row)
    return rows


def rule_substrate(name: str, listed: list[str]) -> str:
    """The pass-rule substrate an evaluation counts toward ("beta-lactoglobulin" counts as
    "beta-lactoglobulin or whey")."""
    for entry in listed:
        if name == entry or name in entry.split(" or "):
            return entry
    raise ValueError(f"substrate '{name}' is not one of the pass rule's {listed}")


def verdict(rows: pd.DataFrame) -> dict[str, Any]:
    """The pass rule of configs/gate3.toml over the primary rows."""
    rule = load_config()["pass_rule"]
    out: dict[str, Any] = {}
    primary = rows[rows["tier"] == "primary"]
    for statistic in ("g3a", "g3b"):
        part = primary[primary["statistic"] == statistic]
        passing = sorted(
            {
                rule_substrate(str(s), list(rule["substrates"]))
                for s in part.loc[part["beats_both_nulls"], "substrate"]
            }
        )
        out[statistic] = {
            "passes": len(passing) >= int(rule["min_substrates"]),
            "substrates_beating_both_nulls": passing,
            "evaluations_run": len(part),
            **{f"beats_{n}": int(part[f"beats_{n}"].sum()) for n in (*NULLS, *CONTROLS)},
            "beats_both_nulls": int(part["beats_both_nulls"].sum()),
        }
    out["gate3_passes"] = bool(out["g3a"]["passes"] and out["g3b"]["passes"])
    return out


def sample_table(samples: Mapping[str, Observed]) -> pd.DataFrame:
    """The observed side as data: DH, its status, sizes and the window of every sample."""
    rows = []
    for s in samples.values():
        prof = observed_profile(s)
        rows.append(
            {
                "sample": s.sample_id,
                "dataset": s.dataset,
                "series": s.series,
                "enzyme": s.enzyme,
                "substrate": s.substrate,
                "dh_percent": s.dh_percent,
                "h_tot_mmol_per_g": s.h_tot,
                "dh_status": s.dh_status,
                "stated_dh_max_percent": s.stated_dh_max,
                "time_s": s.time_s,
                "dose_percent": s.dose_percent,
                "rows": len(s.frame),
                "peptides_in_window": prof.peptides,
                "cut_sites": prof.sites,
                "intact_fraction_observed": intact_fraction(s),
                "window_min_length": s.window.min_length,
                "window_max_length": s.window.max_length,
                "window_mass_da": (
                    f"{s.window.min_mass_da}-{s.window.max_mass_da}"
                    if s.window.min_mass_da is not None
                    else ""
                ),
            }
        )
    return pd.DataFrame(rows)


def run_evaluations(
    evaluations: list[Evaluation],
    samples: Mapping[str, Observed],
    params_by_name: Mapping[str, EngineParams],
    *,
    resamples: int,
    seed: int,
    label: str,
    comparators: Iterable[str] = COMPARATORS,
    shares: Mapping[str, float] | None = None,
    dh_shift: float = 0.0,
    cache: dict[tuple[Any, ...], Simulated] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score every evaluation; returns the statistic rows and the per-sample rows."""
    rows, per_sample = [], []
    for evaluation in evaluations:
        params = params_by_name[evaluation.params]
        results = []
        for sample_id in evaluation.samples:
            sample = samples[sample_id].restricted(evaluation.classes, evaluation.region)
            if sample.dh_percent + dh_shift <= 0:
                continue
            potato_shares = shares if sample.substrate == POTATO_SUBSTRATE else None
            result = evaluate_sample(
                sample,
                params,
                comparators=comparators,
                shares=potato_shares,
                dh_percent=sample.dh_percent + dh_shift if dh_shift else None,
                cache=cache,
                cache_key=(label, evaluation.params, evaluation.classes, evaluation.region),
            )
            results.append(result)
            per_sample.append(
                {
                    "params_set": label,
                    "evaluation": evaluation.id,
                    "sample": sample_id,
                    "dh_percent": result.dh_percent,
                    "observed_sites": result.observed.sites,
                    "observed_peptides": result.observed.peptides,
                    "site_rank": result.site_rank,
                    "intact_fraction_observed": result.intact_observed,
                    "intact_fraction_model": result.intact_simulated,
                    **{
                        f"g3a_{name}": g3a(result.observed, prof)
                        for name, prof in result.simulated.items()
                    },
                    **{
                        f"g3b_{name}": g3b(result.observed, prof)
                        for name, prof in result.simulated.items()
                    },
                }
            )
        for row in score(evaluation, results, resamples=resamples, seed=seed):
            rows.append({"params_set": label, **row})
    return pd.DataFrame(rows), pd.DataFrame(per_sample)
