"""Dataset registry: every external file the project reads is declared in configs/datasets.toml.

Three access tiers decide where a dataset lives and who puts it there:
  open       - downloaded from its URL into data/raw/<name>/
  curated    - transcribed from a paper and committed under data/curated/<name>/
  restricted - needs written permission; placed by hand under data/restricted/<name>/
Each file is pinned by SHA-256 so a run can state exactly which bytes it used.
"""

from __future__ import annotations

import hashlib
import http.client
import shutil
import time
import tomllib
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from bitterload import paths

MANIFEST = paths.CONFIGS / "datasets.toml"
TIER_DIRS = {"open": paths.RAW, "curated": paths.CURATED, "restricted": paths.RESTRICTED}
USER_AGENT = "bitterload-fetch/0.1"
ATTEMPTS = 3  # tries per file before it is reported as failed
PAUSE_S = 10.0  # seconds between tries


@dataclass(frozen=True)
class DataFile:
    name: str
    url: str = ""
    sha256: str = ""


@dataclass(frozen=True)
class Dataset:
    name: str
    title: str
    access: str
    licence: str
    source: str
    used_in: tuple[str, ...] = ()
    files: tuple[DataFile, ...] = field(default_factory=tuple)

    @property
    def directory(self) -> Path:
        return TIER_DIRS[self.access] / self.name

    def path(self, file_name: str) -> Path:
        return self.directory / file_name


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(manifest: Path = MANIFEST) -> dict[str, Dataset]:
    raw = tomllib.loads(manifest.read_text())
    datasets = {}
    for name, entry in raw.get("datasets", {}).items():
        if entry["access"] not in TIER_DIRS:
            raise ValueError(f"{name}: access must be one of {sorted(TIER_DIRS)}")
        datasets[name] = Dataset(
            name=name,
            title=entry["title"],
            access=entry["access"],
            licence=entry["licence"],
            source=entry["source"],
            used_in=tuple(entry.get("used_in", ())),
            files=tuple(DataFile(**f) for f in entry.get("files", ())),
        )
    return datasets


def file_state(dataset: Dataset, data_file: DataFile) -> str:
    """One of: missing, unpinned, ok, mismatch."""
    path = dataset.path(data_file.name)
    if not path.exists():
        return "missing"
    if not data_file.sha256:
        # Curated files are committed, so git already pins them.
        return "ok" if dataset.access == "curated" else "unpinned"
    return "ok" if sha256_of(path) == data_file.sha256 else "mismatch"


def download(
    url: str,
    target: Path,
    *,
    sha256: str = "",
    attempts: int = ATTEMPTS,
    pause: float = PAUSE_S,
) -> None:
    """Stream a URL to target through a temporary file, retrying after a pause on failure.

    A body shorter than the announced length, or one that misses the pinned checksum, counts as
    a failed attempt: a dropped connection otherwise leaves a truncated file behind.
    """
    partial = target.with_name(target.name + ".part")
    for attempt in range(1, attempts + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with (
                urllib.request.urlopen(request, timeout=120) as response,
                partial.open("wb") as out,
            ):
                shutil.copyfileobj(response, out)
                announced = response.headers.get("Content-Length")
            received = partial.stat().st_size
            if announced is not None and received != int(announced):
                raise OSError(f"truncated download: {received} of {announced} bytes")
            if sha256 and attempt < attempts and sha256_of(partial) != sha256:
                raise OSError("downloaded file does not match its pinned checksum")
            partial.replace(target)
            return
        except (OSError, http.client.HTTPException):
            partial.unlink(missing_ok=True)
            if attempt == attempts:
                raise
            time.sleep(pause)


def fetch(dataset: Dataset, *, force: bool = False) -> list[tuple[DataFile, str, str]]:
    """Download an open dataset's files; (file, state, error) for each, state "failed" on error.

    A failed file does not stop the others, so one flaky server cannot hide the rest.
    """
    if dataset.access != "open":
        raise ValueError(f"{dataset.name} is {dataset.access}: it is not downloaded automatically")
    dataset.directory.mkdir(parents=True, exist_ok=True)
    states = []
    for data_file in dataset.files:
        target = dataset.path(data_file.name)
        if force or not target.exists():
            try:
                download(data_file.url, target, sha256=data_file.sha256)
            except (OSError, http.client.HTTPException) as error:
                states.append((data_file, "failed", f"{type(error).__name__}: {error}"))
                continue
        states.append((data_file, file_state(dataset, data_file), ""))
    return states


def require(name: str, file_name: str) -> Path:
    """Path of a registered file, verified against its pinned checksum."""
    dataset = load_manifest()[name]
    data_file = next(f for f in dataset.files if f.name == file_name)
    state = file_state(dataset, data_file)
    if state in {"missing", "mismatch"}:
        raise FileNotFoundError(f"{name}/{file_name} is {state}; run `bitterload data status`")
    return dataset.path(file_name)
