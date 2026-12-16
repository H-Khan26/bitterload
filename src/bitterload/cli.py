"""Command line entry point: `bitterload <group> <command>`."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

from bitterload import (
    checks,
    digest,
    engine,
    enzymes,
    features,
    gate3run,
    labels,
    merops,
    mixture,
    parameters,
    peptidome,
    prereg,
    registry,
    ruledigest,
    rungs,
    runs,
    skeleton,
    substrate,
)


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
    failures = []
    for name in names:
        for data_file, state, error in registry.fetch(manifest[name], force=args.force):
            path = manifest[name].path(data_file.name)
            if state == "unpinned":
                print(f"unpinned  {name}/{data_file.name} sha256={registry.sha256_of(path)}")
            else:
                print(f"{state:9s} {name}/{data_file.name}" + (f"  {error}" if error else ""))
            if state in {"failed", "mismatch"}:
                failures.append(f"{state} {name}/{data_file.name} {error}".rstrip())
    for failure in failures:
        print(f"FAIL {failure}")
    print(f"{len(failures)} file(s) failed")
    return int(bool(failures))


def _features_list(_: argparse.Namespace) -> int:
    held = features.cache_state()
    for name, featuriser in features.REGISTRY.items():
        extra = featuriser.extra or "-"
        print(
            f"{name:14s} dim={featuriser.dimension:5d} extra={extra:5s} "
            f"cached={held[name]:5d}  {featuriser.description}"
        )
    return 0


def _ladder_list(_: argparse.Namespace) -> int:
    for rung in rungs.DEFAULT_LADDER:
        width = sum(features.get(name).dimension for name in rung.features)
        extras = ",".join(rung.extras) or "-"
        censoring = "tobit" if rung.use_censored else "observed-only"
        print(
            f"{rung.name:22s} head={rung.head:7s} {censoring:14s} dim={width:5d} "
            f"extras={extras:9s} grid={len(rung.grid)}  features={'+'.join(rung.features)}"
        )
    return 0


def _substrate_build(args: argparse.Namespace) -> int:
    for name in args.names:
        chains = substrate.build(name, refresh=args.refresh)
        directory = substrate.write(name, chains)
        residues = sum(chain.length for chain in chains)
        shares = mixture.normalised(
            substrate.mass_shares(name) or mixture.equal_shares(chains), chains
        )
        h_tot = mixture.h_tot_mmol_per_g(chains, shares)
        print(
            f"{name}: {len(chains)} mature chains, {residues} residues, "
            f"h_tot {h_tot:.3f} mmol/g -> {directory}"
        )
    return 0


def _peptidome_build(args: argparse.Namespace) -> int:
    for name in args.names or peptidome.names():
        frame = peptidome.build(name)
        limits = peptidome.detectable(peptidome.load_config(name))
        problems = peptidome.range_problems(frame, limits)
        directory = peptidome.write(name, frame)
        observed = peptidome.observed_range(frame)
        print(
            f"{name}: {len(frame)} rows, {frame['peptide'].nunique()} peptides, "
            f"{frame['sample'].nunique()} samples, lengths {observed.min_length}-"
            f"{observed.max_length}, mass {observed.min_mass_da:.4f}-{observed.max_mass_da:.4f} Da"
            f" -> {directory}"
        )
        for problem in problems:
            print(f"error: detectable range in the config does not match the data: {problem}")
        if problems:
            return 1
    return 0


def _peptidome_summary(args: argparse.Namespace) -> int:
    for name in args.names or peptidome.names():
        config = peptidome.load_config(name)
        frame = peptidome.read(name)
        tables = peptidome.summarise(name, frame)
        run = runs.start_run("phase3/peptidomes", {"peptidome": name, "config": config}, seed=0)
        for file_key in ("peptides_file", "sdrf_file", "parameters_file"):
            if config.get(file_key):
                run.use(config["raw_dataset"], config[file_key])
        run.use_frame(f"peptidome/{name}", frame)
        if config.get("substrate"):
            for path in substrate.source_files(config["substrate"]):
                run.use_file(path)
        for table_name, table in tables.items():
            table.to_csv(run.directory / f"{table_name}.csv", index=False)
        run.write_record()
        samples = tables["samples"]
        headline = samples[samples["rows"] == "all rows"]
        matched = 1.0 - samples.loc[samples["rows"] == "MS/MS rows", "peptides"].sum() / len(frame)
        print(
            f"{name}: {len(headline)} samples, "
            f"{int(headline['peptides'].min())}-{int(headline['peptides'].max())} peptides each, "
            f"{matched:.1%} of rows quantified by matching, "
            f"top-100 intensity share {headline['top100_intensity_share'].min():.2f}-"
            f"{headline['top100_intensity_share'].max():.2f}"
        )
        print(f"-> {run.directory}")
    return 0


def _enzymes_list(_: argparse.Namespace) -> int:
    for preparation in enzymes.load().values():
        activities = ", ".join(c.name for c in preparation.components) or preparation.note
        print(f"{preparation.model_class}  {preparation.label:32s} {activities}")
    return 0


def _parse_shares(pairs: list[str]) -> dict[str, float] | None:
    """ACCESSION=VALUE pairs from --share; raises ValueError naming the bad entry."""
    if not pairs:
        return None
    shares: dict[str, float] = {}
    for pair in pairs:
        accession, sign, value = (part.strip() for part in pair.partition("="))
        if not sign or not accession or not value:
            raise ValueError(f"--share '{pair}' is not ACCESSION=VALUE")
        if accession in shares:
            raise ValueError(f"--share names {accession} more than once")
        try:
            shares[accession] = float(value)
        except ValueError:
            raise ValueError(f"--share '{pair}': '{value}' is not a number") from None
    return shares


def _digest_inputs(args: argparse.Namespace) -> list[str]:
    """Every problem with the digest arguments that can be found before any work starts."""
    found = []
    if args.substrate not in substrate.names():
        found.append(f"unknown substrate '{args.substrate}'; configs: {substrate.names()}")
    if not 0.0 < args.dh <= 100.0:
        found.append(f"--dh {args.dh} is outside (0, 100]")
    if not (math.isfinite(args.h_tot) and args.h_tot > 0.0):
        found.append(f"--h-tot {args.h_tot} must be a positive finite number")
    if args.preset and args.params:
        found.append("give --preset or --params, not both")
    if args.mechanism != ruledigest.MECHANISM and not (args.preset or args.params):
        found.append(
            f"mechanism '{args.mechanism}' is not implemented; the rule-level engine "
            f"supports only '{ruledigest.MECHANISM}'"
        )
    # --replicates and --seed only matter to Monte Carlo; the expected method ignores them.
    if args.method == "monte-carlo" and args.replicates < 1:
        found.append("--replicates must be at least 1")
    try:
        _parse_shares(args.share)
    except ValueError as error:
        found.append(str(error))
    return found


def _digest(args: argparse.Namespace) -> int:
    problems = _digest_inputs(args)
    preparations = enzymes.load()
    preparation = preparations.get(args.enzyme) or enzymes.resolve(args.enzyme, preparations)
    if preparation is None:
        problems.append(f"no enzyme definition matches '{args.enzyme}'")
    if problems or preparation is None:
        for problem in problems:
            print(f"error: {problem}")
        return 1
    chains = substrate.build(args.substrate)
    spec = digest.DigestSpec(
        substrate=args.substrate,
        enzyme=preparation.key,
        dh_percent=args.dh,
        h_tot_reported=args.h_tot,
        mechanism=args.mechanism,
        replicates=args.replicates,
        seed=args.seed,
    )
    try:
        shares = mixture.normalised(
            _parse_shares(args.share)
            or substrate.mass_shares(args.substrate)
            or mixture.equal_shares(chains),
            chains,
        )
        params = _engine_params(args)
        digester: ruledigest.RuleDigester | engine.Engine
        if params is None:
            digester = ruledigest.RuleDigester(shares, method=args.method)
        else:
            digester = engine.Engine(params, shares=shares, method=args.method)
        result = digester.run(spec, chains, preparation)
    except ValueError as error:
        print(f"error: {error}")
        return 1
    config = {
        "engine": "ruledigest" if params is None else "engine",
        "params": None if params is None else params.to_dict(),
        "method": digester.method,
        "spec": asdict(spec),
        "mass_shares": shares,
        "mass_shares_source": (
            "--share"
            if args.share
            else (
                "substrate config"
                if substrate.mass_shares(args.substrate)
                else "equal per parent protein"
            )
        ),
        "chains": [chain.chain_id for chain in chains],
    }
    run = runs.start_run("digest", config, seed=spec.seed)
    for path in substrate.source_files(args.substrate):
        run.use_file(path)
    result.peptidome.to_parquet(run.directory / "peptidome.parquet", index=False)
    result.diagnostics.to_csv(run.directory / "diagnostics.csv", index=False)
    if result.stages is not None:
        result.stages.to_csv(run.directory / "stages.csv", index=False)
    run.write_record()

    totals = ruledigest.summary(result, spec.h_tot_reported)
    print(
        f"{spec.substrate} + {preparation.label} at DH {spec.dh_percent}% "
        f"(h_tot {spec.h_tot_reported}, {digester.method}): {int(totals['peptides'])} peptides, "
        f"DH reached {totals['dh_reached_percent']:.4f}%, "
        f"peptide mass {totals['peptide_g_per_g_protein']:.6f} g/g "
        f"(1 + water {totals['water_g_per_g_protein']:.6f})"
    )
    diagnostics = result.diagnostics
    for row in diagnostics[diagnostics["status"] == "saturated"].itertuples():
        print(
            f"saturated {row.chain_id} ({row.protein_class}): p = {row.p_raw:.3f}, "
            f"{row.sites} sites of {row.bonds} bonds, bond fraction "
            f"{row.bond_fraction_reached:.3f} of {row.bond_fraction_target:.3f}"
        )
    ignored = diagnostics["ignored_components"].dropna().unique()
    if len(ignored):
        print(f"ignored exopeptidase components: {ignored[0]}")
    print(f"-> {run.directory}")
    return 0


def _engine_params(args: argparse.Namespace) -> parameters.EngineParams | None:
    """Engine parameters from --preset or a --params JSON file; None for the rule engine."""
    if args.preset:
        return parameters.preset(args.preset)
    if args.params:
        return parameters.EngineParams.from_dict(json.loads(Path(args.params).read_text()))
    return None


def _engine_matrices(_: argparse.Namespace) -> int:
    print(f"-> {merops.write()}")
    return 0


def _engine_presets(_: argparse.Namespace) -> int:
    for name, entry in parameters.presets().items():
        plans = sorted(entry.get("plans", {})) or "none"
        print(f"{name:10s} allocation {entry.get('allocation', 'per-chain')}, plans for {plans}")
    return 0


def _skeleton(_: argparse.Namespace) -> int:
    skeleton.run()
    return 0


def _labels_build(_: argparse.Namespace) -> int:
    labels.run()
    return 0


def _prereg_status(_: argparse.Namespace) -> int:
    print(prereg.state())
    return 0


def _prereg_lock(args: argparse.Namespace) -> int:
    record = prereg.lock(Path(args.predictions))
    print(f"locked {record['predictions']} sha256={record['predictions_sha256']}")
    return 0


def _gate3(args: argparse.Namespace) -> int:
    if args.stage == "unfitted":
        gate3run.run_unfitted(args.resamples)
    elif args.stage == "fitted":
        gate3run.run_fitted(args.resamples)
    else:
        gate3run.run_fitted(args.resamples, full=True)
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

    pep = groups.add_parser("peptidome", help="measured peptidomes").add_subparsers(
        dest="command", required=True
    )
    pep_build = pep.add_parser("build", help="build measured peptidome tables from pinned raw data")
    pep_build.add_argument("names", nargs="*", help="peptidome config names; default is all")
    pep_build.set_defaults(run=_peptidome_build)
    pep_summary = pep.add_parser("summary", help="descriptive summary run under results/phase3")
    pep_summary.add_argument("names", nargs="*", help="peptidome config names; default is all")
    pep_summary.set_defaults(run=_peptidome_summary)

    enz = groups.add_parser("enzymes", help="enzyme preparations").add_subparsers(
        dest="command", required=True
    )
    enz.add_parser("list", help="model class and activities of each preparation").set_defaults(
        run=_enzymes_list
    )

    eng = groups.add_parser("engine", help="digestion engine parameters").add_subparsers(
        dest="command", required=True
    )
    eng.add_parser(
        "matrices", help="derive the MEROPS matrices into configs/merops_matrices.toml"
    ).set_defaults(run=_engine_matrices)
    eng.add_parser("presets", help="list the presets in configs/engine.toml").set_defaults(
        run=_engine_presets
    )

    feat = groups.add_parser("features", help="peptide featurisers").add_subparsers(
        dest="command", required=True
    )
    feat.add_parser("list", help="name, width, extra and cached rows of each").set_defaults(
        run=_features_list
    )

    lad = groups.add_parser("ladder", help="threshold-predictor ladder").add_subparsers(
        dest="command", required=True
    )
    lad.add_parser("list", help="each (features, head) rung of the ladder").set_defaults(
        run=_ladder_list
    )

    dig = groups.add_parser(
        "digest", help="simulate a peptidome (rule-level engine, or --preset / --params)"
    )
    dig.add_argument("--substrate", required=True, help="substrate config name, such as soy")
    dig.add_argument("--enzyme", required=True, help="preparation key or name, such as alcalase")
    dig.add_argument("--dh", type=float, required=True, help="degree of hydrolysis in percent")
    dig.add_argument("--h-tot", type=float, required=True, help="mmol/g behind the reported DH")
    dig.add_argument("--mechanism", default="one-by-one", choices=digest.MECHANISMS)
    dig.add_argument(
        "--method",
        default="expected",
        choices=ruledigest.METHODS,
        help="exact expected peptidome, or Monte Carlo over replicate molecules",
    )
    dig.add_argument("--replicates", type=int, default=200, help="monte-carlo digests per chain")
    dig.add_argument("--seed", type=int, default=0)
    dig.add_argument("--preset", help="engine preset from configs/engine.toml, such as phase3")
    dig.add_argument("--params", help="JSON file of engine parameters (EngineParams.to_dict)")
    dig.add_argument(
        "--share",
        action="append",
        default=[],
        metavar="ACCESSION=VALUE",
        help="mass share of a parent protein; give one per protein (default: equal shares)",
    )
    dig.set_defaults(run=_digest)

    groups.add_parser(
        "skeleton", help="exploratory Phase 1 run: every treatment to baselines, scored"
    ).set_defaults(run=_skeleton)

    lab = groups.add_parser("labels", help="bitter-threshold labels").add_subparsers(
        dest="command", required=True
    )
    lab.add_parser(
        "build", help="build the label table, the modelling table and the held-out splits"
    ).set_defaults(run=_labels_build)

    pre = groups.add_parser("prereg", help="prediction lock").add_subparsers(
        dest="command", required=True
    )
    pre.add_parser("status", help="open, locked or broken").set_defaults(run=_prereg_status)
    lock = pre.add_parser("lock", help="hash the analysis plan and a prediction file")
    lock.add_argument("predictions", help="prediction file inside the repository")
    lock.set_defaults(run=_prereg_lock)

    gate = groups.add_parser("gate3", help="Gate 3: simulated against measured peptidomes")
    gate.add_argument("--stage", default="unfitted", choices=("unfitted", "fitted", "all"))
    gate.add_argument("--resamples", type=int, help="bootstrap resamples (default: config)")
    gate.set_defaults(run=_gate3)

    groups.add_parser("check", help="validate configs and curated tables").set_defaults(run=_check)

    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
