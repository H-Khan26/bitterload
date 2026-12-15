"""Featuriser registry: peptide sequences in, a named numeric matrix out.

Every featuriser is a pure function of the peptide alone, so a row can be cached on disk by
peptide and featuriser version and reused for the whole audit. The cache lives under
data/interim/features and is keyed by name and version; bump a featuriser's version to invalidate
its rows. Rows are always computed in sorted order over the distinct peptides, so the matrix does
not depend on the order the caller asks in.

`baseline` is the bar the ladder has to beat and is deliberately nothing but molecular weight,
length and amino-acid composition. Featurisers that need an optional extra (`chem` for
fingerprints, `plm` for language models) declare it and import it only when called.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from bitterload import chem, embed, paths, scales, smiles

CACHE_DIR = paths.INTERIM / "features"
MAX_LENGTH = 40  # the longest peptide the threshold tables and the digests are expected to carry
TERMINAL_SCALES = ("kd", "eisenberg", "bulkiness", "volume")
POSITION_DEPTH = 3  # residues encoded from each end, which covers a tripeptide exactly
POSITION_SCALES = ("kd", "volume", "polarity")
RESIDUES = tuple(sorted(chem.AMINO_ACIDS))


@dataclass(frozen=True)
class Featuriser:
    name: str
    version: str
    columns: tuple[str, ...]
    compute: Callable[[Sequence[str]], np.ndarray]
    extra: str = ""  # optional dependency group this featuriser needs, "" when none
    description: str = ""

    @property
    def dimension(self) -> int:
        return len(self.columns)

    def cache_path(self, directory: Path = CACHE_DIR) -> Path:
        return directory / f"{self.name}-v{self.version}.npz"


@dataclass(frozen=True)
class FeatureMatrix:
    """Values for the peptides asked for, in that order, plus how many rows the cache supplied."""

    name: str
    peptides: tuple[str, ...]
    columns: tuple[str, ...]
    values: np.ndarray
    cached: int = 0
    computed: int = 0

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.values, index=list(self.peptides), columns=list(self.columns))


REGISTRY: dict[str, Featuriser] = {}


def register(featuriser: Featuriser) -> Featuriser:
    if featuriser.name in REGISTRY:
        raise ValueError(f"featuriser '{featuriser.name}' is already registered")
    REGISTRY[featuriser.name] = featuriser
    return featuriser


def get(name: str) -> Featuriser:
    if name not in REGISTRY:
        raise KeyError(f"unknown featuriser '{name}'; known: {sorted(REGISTRY)}")
    return REGISTRY[name]


def check_peptides(peptides: Sequence[str], *, max_length: int = MAX_LENGTH) -> None:
    """Reject anything the featurisers are not defined on, naming the first few offenders.

    The length ceiling is a guard, not a property of the featurisers: raise it deliberately if a
    digest produces longer peptides than the threshold tables ever covered.
    """
    bad = sorted({p for p in peptides if not chem.is_canonical(p) or len(p) < 2})
    if bad:
        raise ValueError(f"not canonical peptides of 2+ residues: {bad[:5]}")
    long = sorted({p for p in peptides if len(p) > max_length})
    if long:
        raise ValueError(f"peptides longer than {max_length} residues: {long[:5]}")


# --- the featuriser bodies -------------------------------------------------------------------


def _counts(peptides: Sequence[str]) -> np.ndarray:
    """Residue counts, one row per peptide, columns in RESIDUES order."""
    values = np.zeros((len(peptides), len(RESIDUES)), dtype=np.float64)
    index = {residue: column for column, residue in enumerate(RESIDUES)}
    for row, peptide in enumerate(peptides):
        for residue in peptide:
            values[row, index[residue]] += 1.0
    return values


def _composition(peptides: Sequence[str]) -> np.ndarray:
    counts = _counts(peptides)
    lengths = np.array([len(p) for p in peptides], dtype=np.float64)
    return counts / lengths[:, None]


def _baseline(peptides: Sequence[str]) -> np.ndarray:
    masses = np.array(
        [chem.peptide_mass(p, monoisotopic=False) for p in peptides], dtype=np.float64
    )
    lengths = np.array([len(p) for p in peptides], dtype=np.float64)
    return np.column_stack([masses, lengths, _composition(peptides)])


def _qvalue(peptides: Sequence[str]) -> np.ndarray:
    return np.array([[chem.q_value(p)] for p in peptides], dtype=np.float64)


def _dipeptide_composition(peptides: Sequence[str]) -> np.ndarray:
    index = {a + b: i for i, (a, b) in enumerate((a, b) for a in RESIDUES for b in RESIDUES)}
    values = np.zeros((len(peptides), len(index)), dtype=np.float64)
    for row, peptide in enumerate(peptides):
        pairs = [peptide[i : i + 2] for i in range(len(peptide) - 1)]
        for pair in pairs:
            values[row, index[pair]] += 1.0
        values[row] /= len(pairs)
    return values


def _physchem(peptides: Sequence[str]) -> np.ndarray:
    rows = []
    for peptide in peptides:
        means = [scales.scale_mean(peptide, scales.SCALES[name]) for name in scales.SCALES]
        kd = [scales.KYTE_DOOLITTLE[r] for r in peptide]
        bulk = [scales.BULKINESS[r] for r in peptide]
        rows.append(
            [
                *means,
                max(kd),
                min(kd),
                max(bulk),
                scales.net_charge(peptide),
                scales.isoelectric_point(peptide),
                sum(r in scales.AROMATIC for r in peptide) / len(peptide),
                sum(r in scales.HYDROPHOBIC for r in peptide) / len(peptide),
                float(sum(r in scales.CATIONIC for r in peptide)),
                float(sum(r in scales.ANIONIC for r in peptide)),
            ]
        )
    return np.array(rows, dtype=np.float64)


_PHYSCHEM_COLUMNS = (
    *(f"{name}_mean" for name in scales.SCALES),
    "kd_max",
    "kd_min",
    "bulkiness_max",
    "net_charge_ph7",
    "pi",
    "aromatic_fraction",
    "hydrophobic_fraction",
    "cationic_residues",
    "anionic_residues",
)


def _terminal(peptides: Sequence[str]) -> np.ndarray:
    index = {residue: column for column, residue in enumerate(RESIDUES)}
    width = 2 * len(RESIDUES) + 2 * len(TERMINAL_SCALES) + 3
    values = np.zeros((len(peptides), width), dtype=np.float64)
    for row, peptide in enumerate(peptides):
        n_terminal, c_terminal = peptide[0], peptide[-1]
        values[row, index[n_terminal]] = 1.0
        values[row, len(RESIDUES) + index[c_terminal]] = 1.0
        offset = 2 * len(RESIDUES)
        for position, residue in ((0, n_terminal), (1, c_terminal)):
            for depth, scale in enumerate(TERMINAL_SCALES):
                column = offset + position * len(TERMINAL_SCALES) + depth
                values[row, column] = scales.SCALES[scale][residue]
        offset += 2 * len(TERMINAL_SCALES)
        values[row, offset] = float(c_terminal in scales.HYDROPHOBIC)
        values[row, offset + 1] = float(c_terminal in scales.AROMATIC)
        # Penultimate residue: P2 of the cut that released the C-terminus, the last residue
        # being P1. For a dipeptide it is the N-terminal residue, so the column repeats nterm_kd.
        values[row, offset + 2] = scales.KYTE_DOOLITTLE[peptide[-2]]
    return values


_TERMINAL_COLUMNS = (
    *(f"nterm_is_{residue}" for residue in RESIDUES),
    *(f"cterm_is_{residue}" for residue in RESIDUES),
    *(f"nterm_{scale}" for scale in TERMINAL_SCALES),
    *(f"cterm_{scale}" for scale in TERMINAL_SCALES),
    "cterm_hydrophobic",
    "cterm_aromatic",
    "cterm_minus1_kd",
)


def _position(peptides: Sequence[str]) -> np.ndarray:
    """Scale values at the first and last POSITION_DEPTH residues, with a present/absent flag.

    Short peptides do not fill both windows; the flag says whether a slot holds a real residue, so
    a dipeptide is not silently read as having a hydrophobic third position.
    """
    per_slot = len(POSITION_SCALES) + 1
    width = 2 * POSITION_DEPTH * per_slot
    values = np.zeros((len(peptides), width), dtype=np.float64)
    for row, peptide in enumerate(peptides):
        slots = [
            *((peptide[i] if i < len(peptide) else None) for i in range(POSITION_DEPTH)),
            *((peptide[-1 - i] if i < len(peptide) else None) for i in range(POSITION_DEPTH)),
        ]
        for slot, residue in enumerate(slots):
            base = slot * per_slot
            if residue is None:
                continue
            values[row, base] = 1.0
            for offset, scale in enumerate(POSITION_SCALES, start=1):
                values[row, base + offset] = scales.SCALES[scale][residue]
    return values


_POSITION_COLUMNS = tuple(
    f"{end}{i + 1}_{label}"
    for end in ("n", "c")
    for i in range(POSITION_DEPTH)
    for label in ("present", *POSITION_SCALES)
)


def _fingerprint(peptides: Sequence[str]) -> np.ndarray:
    return smiles.morgan_counts(peptides).astype(np.float64)


def _language_model(key: str) -> Callable[[Sequence[str]], np.ndarray]:
    def compute(peptides: Sequence[str]) -> np.ndarray:
        return embed.embed(key, peptides).astype(np.float32)

    return compute


register(
    Featuriser(
        name="baseline",
        version="1",
        columns=("mw_average_da", "length", *(f"frac_{r}" for r in RESIDUES)),
        compute=_baseline,
        description="molecular weight, length and amino-acid composition; the bar to beat",
    )
)
register(
    Featuriser(
        name="qvalue",
        version="1",
        columns=("ney_q_cal_per_mol",),
        compute=_qvalue,
        description="Ney's Q-value alone",
    )
)
register(
    Featuriser(
        name="aac",
        version="1",
        columns=tuple(f"frac_{r}" for r in RESIDUES),
        compute=_composition,
        description="amino-acid composition",
    )
)
register(
    Featuriser(
        name="dpc",
        version="1",
        columns=tuple(f"dp_{a}{b}" for a in RESIDUES for b in RESIDUES),
        compute=_dipeptide_composition,
        description="dipeptide composition",
    )
)
register(
    Featuriser(
        name="physchem",
        version="1",
        columns=_PHYSCHEM_COLUMNS,
        compute=_physchem,
        description="hydrophobicity scales, charge at pH 7, pI, aromaticity and bulkiness",
    )
)
register(
    Featuriser(
        name="terminal",
        version="1",
        columns=_TERMINAL_COLUMNS,
        compute=_terminal,
        description="N- and C-terminal residue identity and hydrophobicity",
    )
)
register(
    Featuriser(
        name="position",
        version="1",
        columns=_POSITION_COLUMNS,
        compute=_position,
        description="position-aware descriptors of the three residues at each end",
    )
)
register(
    Featuriser(
        name="fingerprint",
        version="1",
        columns=tuple(f"ecfp4_{bit}" for bit in range(2048)),
        compute=_fingerprint,
        extra="chem",
        description="Morgan/ECFP4 counts folded to 2048 bits from the free-peptide SMILES",
    )
)
for _model in embed.LANGUAGE_MODELS.values():
    register(
        Featuriser(
            name=_model.key,
            version="1",
            columns=tuple(f"{_model.key}_{i}" for i in range(_model.dimension)),
            compute=_language_model(_model.key),
            extra="plm",
            description=(
                f"frozen {_model.repo} ({_model.parameters}) embedding, mean-pooled over residues"
            ),
        )
    )


# --- caching ---------------------------------------------------------------------------------


# Cache files decompress slowly and an inner loop re-reads the same one many times, so a loaded
# table is kept in memory and reused while the file on disk has not changed under it.
_MEMO: dict[Path, tuple[float, int, dict[str, np.ndarray], tuple[str, ...]]] = {}


def _read_cache(path: Path) -> tuple[dict[str, np.ndarray], tuple[str, ...]]:
    """Cached rows and the column names they were written under."""
    if not path.exists():
        return {}, ()
    stat = path.stat()
    remembered = _MEMO.get(path)
    if remembered is not None and remembered[:2] == (stat.st_mtime, stat.st_size):
        return dict(remembered[2]), remembered[3]
    with np.load(path, allow_pickle=False) as stored:
        peptides = [str(p) for p in stored["peptides"]]
        values = stored["values"]
        columns = tuple(str(c) for c in stored["columns"]) if "columns" in stored else ()
    rows = dict(zip(peptides, values, strict=True))
    _MEMO[path] = (stat.st_mtime, stat.st_size, dict(rows), columns)
    return rows, columns


def _write_cache(path: Path, rows: dict[str, np.ndarray], columns: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted(rows)
    # A unique temporary name, so two processes writing the same cache cannot collide on it.
    temporary = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(
        temporary,
        peptides=np.array(keys, dtype=np.str_),
        values=np.array([rows[key] for key in keys]),
        columns=np.array(columns, dtype=np.str_),
    )
    temporary.replace(path)
    stat = path.stat()
    _MEMO[path] = (stat.st_mtime, stat.st_size, dict(rows), columns)


def featurise(
    name: str,
    peptides: Sequence[str],
    *,
    cache: bool = True,
    cache_dir: Path = CACHE_DIR,
) -> FeatureMatrix:
    """Matrix for these peptides, computing only the rows the cache does not already hold."""
    featuriser = get(name)
    check_peptides(peptides)
    wanted = sorted(set(peptides))
    path = featuriser.cache_path(cache_dir)
    stored, stored_columns = _read_cache(path) if cache else ({}, ())
    # A cache file is keyed by version alone, so a featuriser whose columns changed without its
    # version being bumped would otherwise hand back rows that no longer mean what the column
    # names say. Comparing the stored names catches a rename or a reorder; a width change is
    # caught even in a file written before the names were recorded.
    if stored:
        width = next(iter(stored.values())).shape
        if width != (featuriser.dimension,):
            raise ValueError(
                f"{name}: cached rows are {width}, expected {(featuriser.dimension,)}; "
                f"delete {path} or bump the featuriser version"
            )
        if stored_columns and stored_columns != featuriser.columns:
            raise ValueError(
                f"{name}: cached columns no longer match the featuriser's; "
                f"delete {path} or bump the featuriser version"
            )
    missing = [peptide for peptide in wanted if peptide not in stored]
    if missing:
        computed = featuriser.compute(missing)
        if computed.shape != (len(missing), featuriser.dimension):
            raise ValueError(
                f"{name}: computed {computed.shape}, expected "
                f"{(len(missing), featuriser.dimension)}"
            )
        stored.update(zip(missing, computed, strict=True))
        if cache:
            _write_cache(path, stored, featuriser.columns)
    # reshape keeps an empty request two-dimensional rather than collapsing it to shape (0,).
    values = np.array([stored[peptide] for peptide in peptides]).reshape(
        len(peptides), featuriser.dimension
    )
    return FeatureMatrix(
        name=name,
        peptides=tuple(peptides),
        columns=featuriser.columns,
        values=values,
        cached=len(wanted) - len(missing),
        computed=len(missing),
    )


def featurise_many(
    names: Sequence[str],
    peptides: Sequence[str],
    *,
    cache: bool = True,
    cache_dir: Path = CACHE_DIR,
) -> FeatureMatrix:
    """Several featurisers side by side, columns prefixed by featuriser name."""
    if not names:
        raise ValueError("featurise_many needs at least one featuriser")
    parts = [featurise(name, peptides, cache=cache, cache_dir=cache_dir) for name in names]
    columns = tuple(f"{part.name}:{column}" for part in parts for column in part.columns)
    return FeatureMatrix(
        name="+".join(names),
        peptides=tuple(peptides),
        columns=columns,
        values=np.column_stack([part.values for part in parts]).astype(np.float64),
        cached=min(part.cached for part in parts),
        computed=max(part.computed for part in parts),
    )


def cache_state(cache_dir: Path = CACHE_DIR) -> dict[str, int]:
    """Peptides held in each featuriser's cache file, for reporting."""
    state = {}
    for name, featuriser in REGISTRY.items():
        path = featuriser.cache_path(cache_dir)
        state[name] = len(_read_cache(path)[0]) if path.exists() else 0
    return state


def problems() -> list[str]:
    """Registry self-consistency, checked offline by `bitterload check`."""
    found = []
    for name, featuriser in REGISTRY.items():
        if featuriser.name != name:
            found.append(f"features.{name}: registered under a different name")
        if len(set(featuriser.columns)) != len(featuriser.columns):
            found.append(f"features.{name}: duplicate column names")
        if not featuriser.columns:
            found.append(f"features.{name}: no columns")
        if featuriser.extra not in {"", "chem", "plm"}:
            found.append(f"features.{name}: unknown extra '{featuriser.extra}'")
    bar = ("mw_average_da", "length", *(f"frac_{r}" for r in RESIDUES))
    if REGISTRY["baseline"].columns != bar:
        found.append("features.baseline: the bar must stay molecular weight, length, composition")
    return found
