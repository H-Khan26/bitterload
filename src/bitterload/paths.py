"""Repository locations. Every module resolves files through these."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CONFIGS = ROOT / "configs"
PREREG = ROOT / "prereg"
RESULTS = ROOT / "results"

DATA = ROOT / "data"
RAW = DATA / "raw"  # fetched from the URLs in configs/datasets.toml; not committed
RESTRICTED = DATA / "restricted"  # permission-gated files placed by hand; not committed
CURATED = DATA / "curated"  # tables transcribed from papers, with provenance; committed
INTERIM = DATA / "interim"  # caches such as embeddings; not committed
PROCESSED = DATA / "processed"  # pipeline outputs such as mature chains; not committed
