"""Run records: each experiment run writes to its own folder with enough provenance to redo it.

results/<experiment>/<UTC timestamp>-<git sha>/run.json records the commit, whether the tree was
dirty, the resolved config and its hash, the seed, and the checksum of every dataset file read.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import pandas as pd

from bitterload import paths, registry

TRACKED_PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "torch", "transformers")


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=paths.ROOT, capture_output=True, text=True, check=False
    )
    return result.stdout.strip()


def config_hash(config: dict[str, Any]) -> str:
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _package_versions() -> dict[str, str]:
    versions = {}
    for package in TRACKED_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    return versions


@dataclass
class Run:
    experiment: str
    config: dict[str, Any]
    seed: int
    directory: Path
    datasets: dict[str, str] = field(default_factory=dict)

    def use(self, dataset: str, file_name: str) -> Path:
        """Resolve a registered data file and record its checksum in the run record."""
        path = registry.require(dataset, file_name)
        self.datasets[f"{dataset}/{file_name}"] = registry.sha256_of(path)
        return path

    def use_file(self, path: Path) -> Path:
        """Record the checksum of an input that is not a registered dataset, keyed by its path."""
        key = str(path.relative_to(paths.ROOT)) if path.is_relative_to(paths.ROOT) else str(path)
        self.datasets[key] = registry.sha256_of(path)
        return path

    def use_frame(self, label: str, frame: pd.DataFrame) -> pd.DataFrame:
        """Record a content hash of an in-memory table, such as one read through a seal."""
        hashed = pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes()
        columns = ",".join(map(str, frame.columns)).encode()
        self.datasets[label] = hashlib.sha256(columns + hashed).hexdigest()
        return frame

    def write_record(self) -> Path:
        record = {
            "experiment": self.experiment,
            "started_utc": self.directory.name.split("-")[0],
            "git_sha": _git("rev-parse", "HEAD"),
            # Run outputs under results/ do not count as uncommitted changes to the code.
            "git_dirty": bool(_git("status", "--porcelain", "--", ".", ":!results")),
            "config": self.config,
            "config_sha256": config_hash(self.config),
            "seed": self.seed,
            "datasets": self.datasets,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": _package_versions(),
        }
        target = self.directory / "run.json"
        target.write_text(json.dumps(record, indent=2, default=str) + "\n")
        return target


def start_run(experiment: str, config: dict[str, Any], *, seed: int) -> Run:
    """Create results/<experiment>/<stamp>-<sha>; runs in the same second get -01, -02, ..."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    sha = _git("rev-parse", "--short", "HEAD") or "nogit"
    parent = paths.RESULTS / experiment
    parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(100):
        directory = parent / (f"{stamp}-{sha}" + (f"-{attempt:02d}" if attempt else ""))
        try:
            directory.mkdir()
        except FileExistsError:
            continue
        return Run(experiment=experiment, config=config, seed=seed, directory=directory)
    raise FileExistsError(f"100 runs of {experiment} started in {stamp}")
