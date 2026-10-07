"""Command-line entry point: ``henonda <command>``."""

import argparse
import logging
import sys


def _stage(args):
    """Run one stage with a START/DONE log line and a job record for `henonda status`."""
    import time

    from henonda.config import load_config
    from henonda.progress import fmt_duration, write_record

    cfg = load_config(args.config, overrides=_overrides(args.set))
    ident = args.pair or args.model or args.config_key or args.key or args.name
    stage = "experiment" if args.name == "experiment" else args.name
    log = logging.getLogger("henonda.stage")
    import signal

    def _terminate(signum, _frame):  # kill, logout, shutdown: leave a clean trace
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _terminate)
    log.info("START %s %s (preset %s, context %s)", stage, ident, cfg.name, cfg.context)
    t0 = time.time()
    try:
        _run_stage(args, cfg)
    except (KeyboardInterrupt, SystemExit):
        log.warning("INTERRUPTED %s %s after %s; rerunning resumes from the last checkpoint",
                    stage, ident, fmt_duration(time.time() - t0))
        write_record(cfg.results_dir, stage, ident, t0, time.time(), cfg.context,
                     status="interrupted")
        raise
    except BaseException:
        log.exception("FAILED %s %s after %s", stage, ident, fmt_duration(time.time() - t0))
        write_record(cfg.results_dir, stage, ident, t0, time.time(), cfg.context, status="failed")
        raise
    t1 = time.time()
    write_record(cfg.results_dir, stage, ident, t0, t1, cfg.context)
    log.info("DONE %s %s in %s", stage, ident, fmt_duration(t1 - t0))


def _run_stage(args, cfg):
    from henonda import stages

    name = args.name
    if name == "design":
        stages.design(cfg, args.out)
    elif name == "modulation":
        stages.modulation(cfg, args.out)
    elif name == "map_features":
        stages.map_features(cfg, args.pairs, args.out)
    elif name == "coarse":
        stages.coarse(cfg, args.pairs, args.pair, args.out)
    elif name == "orbits":
        stages.orbits(cfg, args.pairs, args.pair, args.coarse, args.out)
    elif name == "labels":
        stages.labels(cfg, args.pairs, args.pair, args.coarse, args.out)
    elif name == "replicas":
        stages.replicas(cfg, args.pairs, args.pair, args.coarse, args.labels, args.out)
    elif name == "dataset":
        stages.dataset(cfg, args.pairs, args.map_features, args.out, args.out2)
    elif name == "train":
        stages.train(cfg, args.model, args.targets, args.transforms, args.out)
    elif name == "aggregate":
        stages.aggregate(cfg, args.targets, args.transforms, args.pred_dir, args.out, args.out2,
                         args.out3)
    elif name == "timehead":
        stages.timehead(cfg, args.pairs, args.pair_da, args.labels_dir, args.config_key, args.out)
    elif name == "experiment":
        stages.experiment(cfg, args.key, args.out, args.out2)
    elif name == "report":
        stages.report(cfg, args.exp_dir, args.out, args.out2)
    elif name in ("long", "gold"):
        stages.continuation(cfg, name, args.pairs, args.pair, args.labels, args.prev, args.out)
    else:
        raise SystemExit(f"unknown stage {name}")


def _overrides(items):
    """``--set a.b=1`` pairs -> nested dict (values parsed as YAML)."""
    import yaml

    out = {}
    for item in items or []:
        key, _, val = item.partition("=")
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(prog="henonda", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    parser.add_argument("-q", "--quiet", action="store_true", help="warnings only")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("version", help="print the package version")
    p_hash = sub.add_parser("hash", help="validate a preset and print its config hash")
    p_hash.add_argument("--config", required=True)
    p_design = sub.add_parser("design", help="write pairs.parquet")
    p_design.add_argument("--config", required=True)
    p_design.add_argument("--out", required=True)
    p_stage = sub.add_parser("stage", help="run one pipeline stage")
    p_stage.add_argument("name")
    p_stage.add_argument("--config", required=True)
    p_stage.add_argument("--set", action="append", help="override, e.g. context=cupy")
    for opt in ("pairs", "pair", "coarse", "labels", "prev", "out", "out2", "out3", "map-features",
                "model", "targets", "transforms", "pred-dir", "pair-da", "labels-dir",
                "config-key", "key", "exp-dir"):
        p_stage.add_argument(f"--{opt}")
    p_merge = sub.add_parser("merge", help="concatenate Parquet tables")
    p_merge.add_argument("--config", required=True)
    p_merge.add_argument("--kind", required=True)
    p_merge.add_argument("--out", required=True)
    p_merge.add_argument("inputs", nargs="+")
    p_bench = sub.add_parser("bench", help="Stage 0 throughput benchmark -> bench.json")
    p_bench.add_argument("--config", required=True)
    p_bench.add_argument("--out", required=True)
    p_est = sub.add_parser("estimate", help="wall time per stage from bench.json")
    p_est.add_argument("--config", required=True)
    p_est.add_argument("--bench", required=True)
    p_est.add_argument("--reduced", help="reduced preset (default: reduced.yaml next to --config)")
    p_est.add_argument("--out", help="write the estimate as JSON")
    p_val = sub.add_parser("validate", help="validate artifacts against their schema")
    p_val.add_argument("--kind", required=True)
    p_val.add_argument("paths", nargs="+")
    sub.add_parser("schema-doc", help="print docs/data_schema.md")
    p_status = sub.add_parser("status", help="progress, running jobs and ETA of a preset")
    p_status.add_argument("--config", required=True)
    p_status.add_argument("--set", action="append", help="override, e.g. context=cupy")
    p_status.add_argument("--slots", type=int, help="jobs running in parallel (default: cores_target)")
    p_status.add_argument("--estimate", help="estimate.json for stages without finished jobs")
    p_status.add_argument("--watch", type=float, help="refresh every WATCH seconds")
    p_run = sub.add_parser("run", help="run Snakemake for a preset: resumable, logged, with status")
    p_run.add_argument("--config", required=True)
    p_run.add_argument("--targets", nargs="+", default=["all"])
    p_run.add_argument("--cores", type=int, default=4)
    p_run.add_argument("--gpu-slots", type=int, default=0)
    p_run.add_argument("--context", choices=["cpu", "cupy"])
    p_run.add_argument("--status-every", type=float, default=600.0,
                       help="seconds between status summaries (0: never)")
    p_run.add_argument("--dry-run", action="store_true")
    p_run.add_argument("extra", nargs=argparse.REMAINDER, help="after --: extra Snakemake args")
    p_check = sub.add_parser("check", help="validate every artifact of a results directory")
    p_check.add_argument("results_dir")
    args = parser.parse_args(argv)
    from henonda.progress import setup_logging

    setup_logging(logging.DEBUG if args.verbose else logging.WARNING if args.quiet else logging.INFO)
    if args.command == "version":
        from henonda import __version__

        print(__version__)
    elif args.command == "hash":
        from henonda.config import config_hash, load_config

        cfg = load_config(args.config)
        print(f"{cfg.name} {config_hash(cfg)}")
    elif args.command == "design":
        from henonda.config import load_config
        from henonda.design import write_pairs

        write_pairs(load_config(args.config), args.out)
    elif args.command == "stage":
        _stage(args)
    elif args.command == "merge":
        from henonda import stages
        from henonda.config import load_config

        stages.merge_tables(load_config(args.config), args.inputs, args.out, args.kind)
    elif args.command == "bench":
        from henonda.bench import run_bench
        from henonda.config import load_config

        run_bench(load_config(args.config), args.config, args.out)
    elif args.command == "estimate":
        import json
        from pathlib import Path

        from henonda.bench import estimate, format_estimate, recommend
        from henonda.config import load_config
        from henonda.io import read_json, write_json

        bench = read_json(args.bench)
        full_cfg = load_config(args.config)
        red_path = args.reduced or str(Path(args.config).with_name("reduced.yaml"))
        est_f = estimate(full_cfg, bench)
        est_r = estimate(load_config(red_path), bench)
        rec = recommend(est_f, est_r)
        print(format_estimate(est_f))
        print(format_estimate(est_r))
        print(f"Recommendation: {rec}  (gpu_slots = {bench.get('gpu_slots_recommended')})")
        if args.out:
            write_json(args.out, {"full": est_f, "reduced": est_r, "recommendation": rec},
                       full_cfg, kind="estimate")
        del json
    elif args.command == "validate":
        from henonda.io import validate

        for p in args.paths:
            validate(p, args.kind)
        print(f"{len(args.paths)} {args.kind} file(s) valid")
    elif args.command == "status":
        import time

        from henonda.config import load_config
        from henonda.status import format_status, pipeline_status

        cfg = load_config(args.config, overrides=_overrides(args.set))
        while True:
            print(format_status(pipeline_status(cfg, slots=args.slots, estimate_path=args.estimate)),
                  flush=True)
            if not args.watch:
                break
            time.sleep(args.watch)
    elif args.command == "run":
        from henonda.runner import run_snakemake

        return run_snakemake(args)
    elif args.command == "check":
        from henonda.io import validate_tree

        counts = validate_tree(args.results_dir)
        for k, v in counts.items():
            print(f"{k:20s} {v:5d} valid")
        print(f"{sum(counts.values())} files valid")
    elif args.command == "schema-doc":
        from henonda.io import schema_markdown

        print(schema_markdown(), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
