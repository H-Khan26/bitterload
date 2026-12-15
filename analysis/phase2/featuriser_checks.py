"""Featuriser determinism, cache behaviour and widths, on the curated threshold peptides.

Each featuriser is run twice over the same peptides in a scratch cache: the first pass computes
every row, the second must be served entirely from disk and must return bit-identical values. The
matrix must also not depend on the order the caller asks in, or on how many extra peptides are
asked for alongside, which is what makes a cached row safe to reuse across splits.

The optional extras are skipped when they are not installed, so this runs in the base environment.

    uv run python analysis/phase2/featuriser_checks.py
"""

import tempfile
import time
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd

from bitterload import features, paths

EXTRA_MODULE = {"chem": "rdkit", "plm": "torch"}


def curated_peptides() -> list[str]:
    """Peptides from both curated threshold tables, de-duplicated."""
    xu = pd.read_csv(paths.CURATED / "xu-chung2019" / "thresholds.csv", comment="#")["seq"]
    rohrl = pd.read_csv(paths.CURATED / "rohrl2026" / "thresholds.csv", comment="#")["sequence"]
    return sorted(set(xu) | set(rohrl))


def available(featuriser: features.Featuriser) -> bool:
    if not featuriser.extra:
        return True
    return find_spec(EXTRA_MODULE[featuriser.extra]) is not None


peptides = curated_peptides()
lengths = pd.Series([len(p) for p in peptides])
print(f"{len(peptides)} distinct curated peptides, lengths {lengths.min()}-{lengths.max()}")
print(f"length counts: {lengths.value_counts().sort_index().to_dict()}\n")

skipped = []
rows = []
with tempfile.TemporaryDirectory() as scratch:
    cache_dir = Path(scratch)
    for name, featuriser in features.REGISTRY.items():
        if not available(featuriser):
            skipped.append(f"{name} (needs the '{featuriser.extra}' extra)")
            continue
        started = time.perf_counter()
        first = features.featurise(name, peptides, cache_dir=cache_dir)
        cold = time.perf_counter() - started

        started = time.perf_counter()
        second = features.featurise(name, peptides, cache_dir=cache_dir)
        warm = time.perf_counter() - started

        assert first.computed == len(peptides), f"{name}: first pass did not compute every row"
        assert first.cached == 0, f"{name}: first pass claimed cache hits"
        assert second.computed == 0, f"{name}: second pass recomputed rows"
        assert second.cached == len(peptides), f"{name}: second pass missed the cache"
        identical = np.array_equal(first.values, second.values)
        assert identical, f"{name}: cached values differ from the computed ones"

        # Order independence: a shuffled request returns the same rows for the same peptides.
        order = np.random.default_rng(0).permutation(len(peptides))
        shuffled = features.featurise(name, [peptides[i] for i in order], cache_dir=cache_dir)
        assert np.array_equal(shuffled.values, first.values[order]), f"{name}: order-dependent"

        # Subset independence: asking for three peptides alone gives the same rows.
        subset = features.featurise(name, peptides[:3], cache_dir=cache_dir)
        assert np.array_equal(subset.values, first.values[:3]), f"{name}: subset-dependent"

        assert first.values.shape == (len(peptides), featuriser.dimension)
        assert len(first.columns) == featuriser.dimension
        finite = int(np.isfinite(first.values).all())
        rows.append(
            {
                "featuriser": name,
                "version": featuriser.version,
                "dimension": featuriser.dimension,
                "extra": featuriser.extra or "-",
                "cold_s": round(cold, 3),
                "warm_s": round(warm, 3),
                "all_finite": bool(finite),
                "nonzero_columns": int((first.values != 0).any(axis=0).sum()),
            }
        )
        print(
            f"{name:14s} dim={featuriser.dimension:5d} cold={cold:7.3f}s warm={warm:7.3f}s "
            f"speedup={cold / max(warm, 1e-9):7.1f}x  finite={bool(finite)}  "
            f"non-constant columns={rows[-1]['nonzero_columns']}"
        )

print()
if skipped:
    print("skipped:", ", ".join(skipped))
print(f"\n{len(rows)} featurisers verified: determinism, cache hits, order and subset invariance")

# The registry's own offline checks, the ones `bitterload check` runs.
assert features.problems() == [], features.problems()
print("registry self-check clean")

# A concatenation must line up with its parts and carry prefixed column names.
pair = features.featurise_many(("baseline", "qvalue"), peptides, cache=False)
baseline = features.featurise("baseline", peptides, cache=False)
qvalue = features.featurise("qvalue", peptides, cache=False)
assert pair.values.shape[1] == baseline.values.shape[1] + qvalue.values.shape[1]
assert np.array_equal(pair.values[:, : baseline.values.shape[1]], baseline.values)
assert np.array_equal(pair.values[:, baseline.values.shape[1] :], qvalue.values)
assert pair.columns[0] == "baseline:mw_average_da"
assert pair.columns[-1] == "qvalue:ney_q_cal_per_mol"
print("concatenation lines up with its parts")

# The baseline must stay exactly molecular weight, length and composition.
assert baseline.columns[:2] == ("mw_average_da", "length")
assert len(baseline.columns) == 22
print("baseline is still mw + length + 20 composition columns")

# Rejections: non-canonical sequences, single residues and over-long peptides.
for bad in (["GX"], ["G"], ["A" * 41], [""]):
    try:
        features.featurise("baseline", bad, cache=False)
    except ValueError:
        continue
    raise AssertionError(f"featurise accepted {bad!r}")
print("non-canonical, single-residue and over-long peptides are rejected")

print("\nsummary")
print(pd.DataFrame(rows).to_string(index=False))
