"""Download each frozen language model, embed the curated peptides, and record what it cost.

For every model: whether the weights download without a login, the licence on its model card, the
parameter count, the embedding width, and the wall time to embed the curated peptides cold and
warm. Correctness checks on the pooling, which is the part that is easy to get wrong at these
lengths:

  special tokens  the pooled vector must not move when padding is added around a sequence, which
                  it does if <cls>, <eos> or <pad> positions leak into the mean
  batching        a peptide embedded alone must match the same peptide embedded in a batch
  distinctness    different peptides must not collapse onto the same vector

A model that needs a gated login is reported and skipped rather than failing the run.

Needs the `plm` extra: uv sync --extra plm

    uv run python analysis/phase2/plm_embeddings.py [model ...]
"""

import sys
import time

import numpy as np
import pandas as pd

from bitterload import embed, features, paths

TOLERANCE = 2e-3  # float32 attention on MPS is not bit-exact between batch shapes
PROBES = ("GV", "FLPF", "VDDDKDFLPF", "PP", "WWW")


def curated_peptides() -> list[str]:
    xu = pd.read_csv(paths.CURATED / "xu-chung2019" / "thresholds.csv", comment="#")["seq"]
    rohrl = pd.read_csv(paths.CURATED / "rohrl2026" / "thresholds.csv", comment="#")["sequence"]
    return sorted(set(xu) | set(rohrl))


def pooling_checks(key: str) -> dict[str, float]:
    """Padding invariance, batch invariance and distinctness of the pooled vectors."""
    alone = np.vstack([embed.embed(key, [peptide]) for peptide in PROBES])
    # One mixed-length batch, which is the case that pads: lengths 2, 4, 10, 2 and 3 together.
    # embed() groups by length and so never pads, which is why this calls the pooling directly.
    padded = embed.pool_batch(key, list(PROBES))
    padding_gap = float(np.abs(alone - padded).max())
    # Going through embed() with a different batch size must agree as well.
    halved = embed.embed(key, list(PROBES), batch_size=2)
    batch_gap = float(np.abs(alone - halved).max())
    norms = np.linalg.norm(alone, axis=1, keepdims=True)
    cosine = (alone / norms) @ (alone / norms).T
    off_diagonal = float(cosine[~np.eye(len(PROBES), dtype=bool)].max())
    return {
        "padding_gap": padding_gap,
        "batch_gap": batch_gap,
        "max_cosine": off_diagonal,
    }


wanted = sys.argv[1:] or list(embed.LANGUAGE_MODELS)
peptides = curated_peptides()
print(f"{len(peptides)} curated peptides, lengths 2-10")
print(f"device: {embed.device()}\n")

rows = []
for key in wanted:
    model_spec = embed.LANGUAGE_MODELS[key]
    print(f"--- {key}: {model_spec.repo} ({model_spec.parameters}, licence {model_spec.licence})")
    started = time.perf_counter()
    try:
        embed.load(key)
    except Exception as error:  # a gated repo, a missing login, or no network
        print(f"    SKIPPED: {type(error).__name__}: {str(error)[:200]}")
        rows.append(
            {
                "model": key,
                "repo": model_spec.repo,
                "parameters": model_spec.parameters,
                "licence": model_spec.licence,
                "dimension": model_spec.dimension,
                "downloaded": False,
                "note": f"{type(error).__name__}",
            }
        )
        continue
    load_seconds = time.perf_counter() - started

    checks = pooling_checks(key)
    print(
        f"    pooling: padding gap {checks['padding_gap']:.2e}, batch gap "
        f"{checks['batch_gap']:.2e}, largest off-diagonal cosine {checks['max_cosine']:.3f}"
    )
    assert checks["padding_gap"] < TOLERANCE, f"{key}: padding changes the pooled vector"
    assert checks["batch_gap"] < TOLERANCE, f"{key}: batch size changes the pooled vector"
    assert checks["max_cosine"] < 0.9999, f"{key}: different peptides pooled to the same vector"

    started = time.perf_counter()
    raw = embed.embed(key, peptides)
    embed_seconds = time.perf_counter() - started

    started = time.perf_counter()
    cold = features.featurise(key, peptides)
    cache_cold = time.perf_counter() - started
    started = time.perf_counter()
    warm = features.featurise(key, peptides)
    cache_warm = time.perf_counter() - started
    assert np.array_equal(cold.values, warm.values), f"{key}: cache returned different values"
    assert warm.computed == 0, f"{key}: cache did not serve the second pass"

    per_peptide = embed_seconds / len(peptides) * 1000.0
    print(
        f"    load {load_seconds:6.1f}s  embed {embed_seconds:6.1f}s "
        f"({per_peptide:.1f} ms/peptide)  cache write {cache_cold:5.1f}s  cache read "
        f"{cache_warm:.3f}s  width {raw.shape[1]}"
    )
    rows.append(
        {
            "model": key,
            "repo": model_spec.repo,
            "parameters": model_spec.parameters,
            "licence": model_spec.licence,
            "dimension": int(raw.shape[1]),
            "downloaded": True,
            "load_s": round(load_seconds, 1),
            "embed_s": round(embed_seconds, 1),
            "ms_per_peptide": round(per_peptide, 1),
            "cache_read_s": round(cache_warm, 3),
            "padding_gap": checks["padding_gap"],
            "note": "",
        }
    )
    embed.unload()

print("\nsummary")
print(pd.DataFrame(rows).to_string(index=False))
print(f"\nembedding cache: {features.CACHE_DIR}")
print("cached rows per featuriser:", features.cache_state())
