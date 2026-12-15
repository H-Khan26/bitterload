"""Frozen protein language model embeddings, mean-pooled over residue positions.

Each model is loaded once, run under no_grad on MPS or CPU, and never fine-tuned. Pooling covers
residue tokens only: the mask drops <cls>, <eos> and padding, which otherwise shift the mean a lot
at the two- to four-residue lengths this project cares about. Peptides are grouped by length so a
batch needs no padding at all.

torch and transformers are in the optional `plm` extra and are imported inside the functions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

BATCH_SIZE = 32


@dataclass(frozen=True)
class LanguageModel:
    key: str
    repo: str
    dimension: int
    parameters: str
    licence: str


# Licences read from each model card on 2026-12-15; neither family is gated.
LANGUAGE_MODELS: dict[str, LanguageModel] = {
    "esm2_8m": LanguageModel("esm2_8m", "facebook/esm2_t6_8M_UR50D", 320, "8M", "MIT"),
    "esm2_35m": LanguageModel("esm2_35m", "facebook/esm2_t12_35M_UR50D", 480, "35M", "MIT"),
    "esm2_150m": LanguageModel("esm2_150m", "facebook/esm2_t30_150M_UR50D", 640, "150M", "MIT"),
    "esm2_650m": LanguageModel("esm2_650m", "facebook/esm2_t33_650M_UR50D", 1280, "650M", "MIT"),
    # ESM-C weights are MIT with an acceptable-use policy attached by the publisher.
    "esmc_300m": LanguageModel("esmc_300m", "biohub/ESMC-300M", 960, "300M", "MIT + AUP"),
    "esmc_600m": LanguageModel("esmc_600m", "biohub/ESMC-600M", 1152, "600M", "MIT + AUP"),
}

_LOADED: dict[str, tuple[Any, Any, Any]] = {}


def device() -> Any:
    """MPS when this Mac offers it, otherwise CPU."""
    import torch  # noqa: PLC0415

    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load(key: str) -> tuple[Any, Any, Any]:
    """Tokeniser, model in eval mode, and the device it sits on; cached per process."""
    import torch  # noqa: PLC0415
    from transformers import AutoModel, AutoTokenizer  # noqa: PLC0415

    if key not in _LOADED:
        model_spec = LANGUAGE_MODELS[key]
        tokeniser = AutoTokenizer.from_pretrained(model_spec.repo)
        # Loading a masked-language checkpoint as a base model leaves the pooling head newly
        # initialised and the language-model head unused. Only last_hidden_state is read here, so
        # neither affects an embedding; the load report naming them is expected.
        model = AutoModel.from_pretrained(model_spec.repo, dtype=torch.float32)
        target = device()
        model.eval().to(target)
        _LOADED[key] = (tokeniser, model, target)
    return _LOADED[key]


def pool_batch(key: str, batch: Sequence[str]) -> np.ndarray:
    """Mean-pool one batch over residue tokens, padding shorter sequences to the longest.

    The mask is the attention mask with the special-token positions removed, so <cls>, <eos> and
    <pad> never enter the mean. A mixed-length batch is the case that exercises it.
    """
    import torch  # noqa: PLC0415

    tokeniser, model, target = load(key)
    encoded = tokeniser(
        list(batch), return_tensors="pt", padding=True, return_special_tokens_mask=True
    )
    special = encoded.pop("special_tokens_mask")
    inputs = {name: tensor.to(target) for name, tensor in encoded.items()}
    with torch.no_grad():
        hidden = model(**inputs).last_hidden_state
    mask = (encoded["attention_mask"] * (1 - special)).to(target).unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
    return pooled.to(torch.float32).cpu().numpy()


def embed(key: str, peptides: Sequence[str], *, batch_size: int = BATCH_SIZE) -> np.ndarray:
    """Mean-pooled residue embeddings, one row per peptide, in the order given."""
    model_spec = LANGUAGE_MODELS[key]
    values = np.zeros((len(peptides), model_spec.dimension), dtype=np.float32)
    by_length: dict[int, list[int]] = {}
    for index, peptide in enumerate(peptides):
        by_length.setdefault(len(peptide), []).append(index)
    for length in sorted(by_length):
        indices = by_length[length]
        for start in range(0, len(indices), batch_size):
            chunk = indices[start : start + batch_size]
            pooled = pool_batch(key, [peptides[i] for i in chunk])
            if pooled.shape[1] != model_spec.dimension:
                raise ValueError(
                    f"{key}: embedding width {pooled.shape[1]} is not the declared "
                    f"{model_spec.dimension}"
                )
            values[chunk] = pooled
    return values


def unload() -> None:
    """Drop loaded weights, so a script can walk several models inside 24 GB."""
    _LOADED.clear()
