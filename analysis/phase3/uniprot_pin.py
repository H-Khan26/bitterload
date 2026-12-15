"""What a stale UniProt checksum does, with and without a byte pin.

UniProt rewrites an entry's JSON on every release, so a sha256 recorded today goes stale on its
own. With a byte pin, a stale checksum makes `bitterload data fetch` download the file again,
fail the comparison, retry until it gives up and exit 1: on a fresh clone that is a long wait
ending in failure, for a file whose sequence never changed. [datasets.uniprot] therefore carries
no sha256 and names its real guard in pinned_by: the sequence_md5 of each substrate config, which
substrate.mature_chains checks on every build.

This writes one small file under data/raw/ (git-ignored) and a manifest beside it, then reports
the state and the fetch outcome under both schemes. It makes no network request.

    uv run python analysis/phase3/uniprot_pin.py
"""

import json

from bitterload import paths, registry

NAME = "uniprot-pin-demo"
STALE = "0" * 64
directory = paths.RAW / NAME
directory.mkdir(parents=True, exist_ok=True)
payload = directory / "P02754.json"
payload.write_text(json.dumps({"primaryAccession": "P02754"}) + "\n")
print(f"cached file {payload.relative_to(paths.ROOT)}, sha256 {registry.sha256_of(payload)[:16]}…")

common = f"""
[datasets.{NAME}]
title = "stale-pin demonstration"
access = "open"
licence = "CC BY 4.0 (UniProt)"
source = "UniProtKB REST API"
"""
pinned = (
    common
    + f'files = [{{ name = "P02754.json", url = "https://example.invalid", sha256 = "{STALE}" }}]\n'
)
guarded = (
    common
    + 'pinned_by = "sequence_md5 in configs/substrates/*.toml"\n'
    + 'files = [{ name = "P02754.json", url = "https://example.invalid" }]\n'
)

for label, text in (("byte pin, gone stale", pinned), ("pinned_by sequence_md5", guarded)):
    manifest = directory / "manifest.toml"
    manifest.write_text(text)
    dataset = registry.load_manifest(manifest)[NAME]
    state = registry.file_state(dataset, dataset.files[0])
    # fetch leaves an existing file alone unless --force, so this is what a fresh `make fetch`
    # reports once the file is on disk.
    outcome = [(f.name, s, e) for f, s, e in registry.fetch(dataset)]
    print(f"{label:24s} state {state:9s} fetch {outcome} exit {int(state == 'mismatch')}")

print(
    "\nA stale byte pin reports mismatch, which `bitterload data fetch` counts as a failure and "
    "re-downloads with --force until ATTEMPTS checksum failures; pinned_by reports ok and stops."
)
for path in (payload, directory / "manifest.toml"):
    path.unlink()
directory.rmdir()
