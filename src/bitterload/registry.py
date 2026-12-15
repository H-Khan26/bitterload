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
ATTEMPTS = 5  # tries in a row that add no bytes before a file is reported as failed
PAUSE_S = 10.0  # seconds between tries, doubled after each try that adds no bytes
MAX_TRIES = 60  # connections per file, however much each one adds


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
    # Why files of this dataset carry no sha256, when something else pins them. A live API that
    # rewrites its payload on every release cannot be pinned by bytes; naming the real guard here
    # keeps `data status` honest instead of reporting every file as unpinned forever.
    pinned_by: str = ""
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
            pinned_by=entry.get("pinned_by", ""),
            files=tuple(DataFile(**f) for f in entry.get("files", ())),
        )
    return datasets


def file_state(dataset: Dataset, data_file: DataFile) -> str:
    """One of: missing, unpinned, ok, mismatch."""
    path = dataset.path(data_file.name)
    if not path.exists():
        return "missing"
    if not data_file.sha256:
        # Curated files are committed, so git already pins them; pinned_by names any other guard.
        return "ok" if dataset.access == "curated" or dataset.pinned_by else "unpinned"
    return "ok" if sha256_of(path) == data_file.sha256 else "mismatch"


def _stream(url: str, partial: Path) -> tuple[int, int | None]:
    """Append the rest of a URL's body to partial; (bytes on disk, total announced or None).

    A non-empty partial file is continued with a Range request; a server that answers with the
    whole body instead starts the file over.
    """
    have = partial.stat().st_size if partial.exists() else 0
    headers = {"User-Agent": USER_AGENT}
    if have:
        headers["Range"] = f"bytes={have}-"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=120) as response:
        resumed = response.status == 206
        if resumed:
            total = response.headers.get("Content-Range", "").rpartition("/")[2]
        else:
            total = response.headers.get("Content-Length", "")
        with partial.open("ab" if resumed else "wb") as out:
            shutil.copyfileobj(response, out)
    return partial.stat().st_size, int(total) if total.isdigit() else None


def download(
    url: str,
    target: Path,
    *,
    sha256: str = "",
    attempts: int = ATTEMPTS,
    pause: float = PAUSE_S,
) -> None:
    """Stream a URL to target through a temporary file, resuming after a dropped connection.

    A try that adds no bytes, or a complete body that misses the pinned checksum, is a failure;
    `attempts` failures in a row raise the last error. Tries that add bytes are capped at MAX_TRIES.
    """
    partial = target.with_name(target.name + ".part")
    partial.unlink(missing_ok=True)
    failures = 0
    for _ in range(MAX_TRIES):
        before = partial.stat().st_size if partial.exists() else 0
        try:
            received, total = _stream(url, partial)
            if total is not None and received < total:
                raise OSError(f"truncated download: {received} of {total} bytes")
            if sha256 and failures + 1 < attempts and sha256_of(partial) != sha256:
                partial.unlink()
                raise OSError("downloaded file does not match its pinned checksum")
            partial.replace(target)
            return
        except (OSError, http.client.HTTPException) as error:
            last_error = error
        after = partial.stat().st_size if partial.exists() else 0
        failures = 0 if after > before else failures + 1
        if failures >= attempts:
            break
        time.sleep(pause * 2**failures)
    partial.unlink(missing_ok=True)
    raise last_error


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
