"""Command line entry point: `bitterload <group> <command>`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from bitterload import checks, enzymes, prereg, registry, substrate


def _data_status(_: argparse.Namespace) -> int:
    for dataset in registry.load_manifest().values():
        for data_file in dataset.files:
            state = registry.file_state(dataset, data_file)
            print(f"{state:9s} {dataset.access:10s} {dataset.name}/{data_file.name}")
        if not dataset.files:
            print(f"{'no files':9s} {dataset.access:10s} {dataset.name}")
    return 0


def _data_fetch(args: argparse.Namespace) -> int:
    manifest = registry.load_manifest()
    names = args.names or [n for n, d in manifest.items() if d.access == "open"]
    failed = False
    for name in names:
        for data_file, state in registry.fetch(manifest[name], force=args.force):
            path = manifest[name].path(data_file.name)
            if state == "unpinned":
                print(f"unpinned  {name}/{data_file.name} sha256={registry.sha256_of(path)}")
            else:
                print(f"{state:9s} {name}/{data_file.name}")
            failed |= state == "mismatch"
    return int(failed)


def _substrate_build(args: argparse.Namespace) -> int:
    for name in args.names:
        chains = substrate.build(name, refresh=args.refresh)
        directory = substrate.write(name, chains)
        residues = sum(chain.length for chain in chains)
        print(f"{name}: {len(chains)} mature chains, {residues} residues -> {directory}")
    return 0


def _enzymes_list(_: argparse.Namespace) -> int:
    for preparation in enzymes.load().values():
        activities = ", ".join(c.name for c in preparation.components) or preparation.note
        print(f"{preparation.model_class}  {preparation.label:32s} {activities}")
    return 0


def _prereg_status(_: argparse.Namespace) -> int:
    print(prereg.state())
    return 0


def _prereg_lock(args: argparse.Namespace) -> int:
    record = prereg.lock(Path(args.predictions))
    print(f"locked {record['predictions']} sha256={record['predictions_sha256']}")
    return 0


def _check(_: argparse.Namespace) -> int:
    problems = checks.run_all()
    for problem in problems:
        print(f"FAIL {problem}")
    print(f"{len(problems)} problem(s)")
    return int(bool(problems))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bitterload", description=__doc__)
    groups = parser.add_subparsers(dest="group", required=True)

    data = groups.add_parser("data", help="registered datasets").add_subparsers(
        dest="command", required=True
    )
    data.add_parser("status", help="state of every registered file").set_defaults(run=_data_status)
    fetch = data.add_parser("fetch", help="download open datasets and verify checksums")
    fetch.add_argument("names", nargs="*", help="dataset names; default is every open dataset")
    fetch.add_argument("--force", action="store_true", help="download again over existing files")
    fetch.set_defaults(run=_data_fetch)

    sub = groups.add_parser("substrate", help="substrate mixtures").add_subparsers(
        dest="command", required=True
    )
    build = sub.add_parser("build", help="write mature chains from UniProt CHAIN features")
    build.add_argument("names", nargs="+", help="substrate config names, such as pea soy")
    build.add_argument("--refresh", action="store_true", help="download the entries again")
    build.set_defaults(run=_substrate_build)

    enz = groups.add_parser("enzymes", help="enzyme preparations").add_subparsers(
        dest="command", required=True
    )
    enz.add_parser("list", help="model class and activities of each preparation").set_defaults(
        run=_enzymes_list
    )

    pre = groups.add_parser("prereg", help="prediction lock").add_subparsers(
        dest="command", required=True
    )
    pre.add_parser("status", help="open, locked or broken").set_defaults(run=_prereg_status)
    lock = pre.add_parser("lock", help="hash the analysis plan and a prediction file")
    lock.add_argument("predictions", help="prediction file inside the repository")
    lock.set_defaults(run=_prereg_lock)

    groups.add_parser("check", help="validate configs and curated tables").set_defaults(run=_check)

    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
