"""Prediction lock: the gate between making predictions and seeing confirmatory outcomes.

The benchmark tables are public, so blinding is procedural. The analysis plan and the prediction
file are hashed into prereg/predictions.lock.json and committed; only then does the corpus module
release confirmatory outcomes. Changing either file afterwards breaks the lock.
"""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from bitterload import paths, registry

ANALYSIS_PLAN = paths.PREREG / "analysis_plan.toml"
LOCK = paths.PREREG / "predictions.lock.json"


def lock(predictions: Path) -> dict[str, str]:
    """Hash the analysis plan and the prediction file into the lock record."""
    if LOCK.exists():
        raise FileExistsError(f"{LOCK} exists: predictions are locked once")
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=paths.ROOT, capture_output=True, text=True, check=False
    ).stdout.strip()
    record = {
        "locked_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": commit,
        "analysis_plan_sha256": registry.sha256_of(ANALYSIS_PLAN),
        "predictions": str(predictions.resolve().relative_to(paths.ROOT)),
        "predictions_sha256": registry.sha256_of(predictions),
    }
    LOCK.write_text(json.dumps(record, indent=2) + "\n")
    return record


def state() -> str:
    """One of: open (no lock), locked, broken (a locked file has changed)."""
    if not LOCK.exists():
        return "open"
    record = json.loads(LOCK.read_text())
    predictions = paths.ROOT / record["predictions"]
    intact = (
        predictions.exists()
        and registry.sha256_of(predictions) == record["predictions_sha256"]
        and registry.sha256_of(ANALYSIS_PLAN) == record["analysis_plan_sha256"]
    )
    return "locked" if intact else "broken"
