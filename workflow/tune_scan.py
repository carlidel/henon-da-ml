"""Tune scan for the report: one machine on a regular (Qx, Qy) grid at a few
modulation amplitudes, tracked to the feature and label horizons and predicted
with the trained survival network.

    python workflow/tune_scan.py design  --root ~/henon-da-ml-tunescan
    python workflow/tune_scan.py run     --root ~/henon-da-ml-tunescan --workers 19
    python workflow/tune_scan.py predict --root ~/henon-da-ml-tunescan --model <results dir of the training>
    python report/tools/make_figures.py <results> <iteration> --tune-scan ~/henon-da-ml-tunescan/tunescan/scan_da.parquet

The scan is a visual check of the model for the report and nothing else: its
pairs are not part of the study design, are never used for training,
calibration or the experiments E1-E7, and live in their own folder outside the
study results. The model is used as trained (weights, feature statistics and
temperatures of the training run); nothing is fitted on the scan.

Design. Family A (one Henon element, sextupole of the preset, octupole 0),
one error realisation shared by every grid point, so that only the tunes and
the modulation amplitude change from point to point. Tunes: ``--n-tunes``
points per axis over the tune range of the preset (which includes the tune box
held out of the training); the Qx and Qy nodes are offset by about half a cell so
that no point sits on Qx = Qy or on a low-order rational tune. Amplitudes: ``--eps`` (default 0, 4, 16, 64: none,
low, medium and the upper end of the training range).

``run`` executes the pipeline stages coarse, orbits and labels of every pair
with the unchanged ``henonda stage`` commands, ``--workers`` at a time, and is
resumable: finished files are kept, tracking resumes from its checkpoints.
Stop with Ctrl-C.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
NAME = "tunescan"
SCAN_CONFIG_CODE = 9_000_000  # seeds the error realisation shared by all grid points


def say(msg: str) -> None:
    try:
        print(f"[tune scan {time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)
    except OSError:
        pass


def scan_config(root: Path, preset: str):
    from henonda.config import load_config

    return load_config(REPO / "configs" / f"{preset}.yaml",
                       overrides={"name": NAME, "results_root": str(root), "context": "cpu"})


def results_dir(root: Path) -> Path:
    return root / NAME


# ---------------------------------------------------------------- design
def design(args) -> int:
    import pandas as pd
    import yaml

    from henonda import io

    root = Path(args.root).expanduser().resolve()
    cfg = scan_config(root, args.preset)
    res = results_dir(root)
    res.mkdir(parents=True, exist_ok=True)
    lo, hi = cfg.space.tune_range
    step = (hi - lo) / args.n_tunes
    # Qx and Qy nodes are offset by half a cell: on Qx = Qy the coupling resonance makes
    # the first-order driving terms of the map features singular
    # (0.31 and 0.77 of a cell, which also keeps the nodes off the low-order rationals)
    tunes_x = lo + step * (np.arange(args.n_tunes) + 0.31)
    tunes_y = lo + step * (np.arange(args.n_tunes) + 0.77)
    rows, index = [], 0
    for eps in args.eps:
        for qy in tunes_y:
            for qx in tunes_x:
                cid = f"G{index:04d}"
                rows.append({
                    "pair_id": f"{cid}_s0", "pair_index": index, "config_id": cid,
                    "config_code": SCAN_CONFIG_CODE, "seed_index": 0, "family": "A",
                    "ood_family": "", "split": "test", "qx": float(qx), "qy": float(qy),
                    "eps": float(eps), "n_elements": 1, "sextupole": [float(cfg.space.sextupole)],
                    "octupole_mu": [0.0], "phase_frac_x": [1.0], "phase_frac_y": [1.0],
                    "bb_tune_shift": 0.0, "bb_separation": 0.0, "long": False, "gold": False})
                index += 1
    if index > 10_000:
        raise SystemExit("more than 10000 pairs: pair ids have four digits")
    pairs = pd.DataFrame(rows)
    (res / "config.resolved.yaml").write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=True))
    io.write_table(pairs, res / "pairs.parquet", cfg, kind="pairs")
    (res / "scan.json").write_text(json.dumps({
        "purpose": "visual check of the trained model for the report; not part of the study",
        "preset": args.preset, "n_tunes": args.n_tunes, "tunes_x": [float(t) for t in tunes_x],
        "tunes_y": [float(t) for t in tunes_y], "tune_step": float(step),
        "eps": [float(e) for e in args.eps], "heldout_box": list(cfg.space.heldout_box),
        "octupole_mu": 0.0, "config_code": SCAN_CONFIG_CODE, "n_pairs": len(pairs)}, indent=1) + "\n")
    say(f"{len(pairs)} pairs ({args.n_tunes} x {args.n_tunes} tunes x {len(args.eps)} amplitudes) in {res}")
    return 0


# ---------------------------------------------------------------- run
def _detach() -> None:
    os.setsid()
    try:
        import ctypes

        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGINT)  # PR_SET_PDEATHSIG
    except OSError:
        pass


def stage_commands(res: Path, pair: str) -> list[tuple[Path, list[str]]]:
    """(output, command) of the tracking stages of one pair, as in workflow/rules/tracking.smk."""
    cfg, pairs = str(res / "config.resolved.yaml"), str(res / "pairs.parquet")
    coarse = res / "coarse" / f"{pair}.npz"
    orbits = res / "orbits" / f"{pair}.parquet"
    labels = res / "labels" / f"{pair}.npz"
    base = ["henonda", "stage"]
    common = ["--config", cfg, "--pairs", pairs, "--pair", pair]
    return [
        (coarse, base + ["coarse"] + common + ["--out", str(coarse)]),
        (orbits, base + ["orbits"] + common + ["--coarse", str(coarse), "--out", str(orbits)]),
        (labels, base + ["labels"] + common + ["--coarse", str(coarse), "--out", str(labels)]),
    ]


def run(args) -> int:
    import pandas as pd

    root = Path(args.root).expanduser().resolve()
    res = results_dir(root)
    if not (res / "pairs.parquet").exists():
        raise SystemExit(f"no scan design in {res}: run the design step first")
    pairs = list(pd.read_parquet(res / "pairs.parquet").pair_id)
    env = {**os.environ, "OMP_NUM_THREADS": "1",
           "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}"}
    for d in ("coarse", "orbits", "labels", "logs/coarse", "logs/orbits", "logs/labels"):
        (res / d).mkdir(parents=True, exist_ok=True)

    mf = res / "map_features.parquet"
    if not mf.exists():
        say("map features of all pairs")
        with open(res / "logs" / "map_features.log", "a") as logf:
            code = subprocess.run(["henonda", "stage", "map_features", "--config",
                                   str(res / "config.resolved.yaml"), "--pairs",
                                   str(res / "pairs.parquet"), "--out", str(mf)], env=env,
                                  stdout=logf, stderr=subprocess.STDOUT, cwd=root).returncode
        if code != 0:
            say(f"map features failed: see {res / 'logs' / 'map_features.log'}")
            return 1

    lock, stop = threading.Lock(), threading.Event()
    running: dict[str, subprocess.Popen] = {}
    stats = {"done": 0, "failed": 0}
    todo = [p for p in pairs if not (res / "labels" / f"{p}.npz").exists()]
    queue = iter(todo)
    say(f"{len(pairs) - len(todo)} of {len(pairs)} pairs already done; {args.workers} workers")
    t_start = time.time()

    def worker():
        while not stop.is_set():
            with lock:
                pair = next(queue, None)
            if pair is None:
                return
            ok = True
            for out, cmd in stage_commands(res, pair):
                if out.exists() or stop.is_set():
                    continue
                stage = cmd[2]
                with open(res / "logs" / stage / f"{pair}.log", "a") as logf:
                    proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT,
                                            cwd=root, preexec_fn=_detach)
                    with lock:
                        running[pair] = proc
                    code = proc.wait()
                with lock:
                    running.pop(pair, None)
                if code != 0:
                    ok = False
                    if not stop.is_set():
                        say(f"FAILED {stage} {pair} (exit {code}): {res / 'logs' / stage / (pair + '.log')}")
                    break
            if stop.is_set():
                return
            with lock:
                stats["done" if ok else "failed"] += 1
                n = stats["done"] + stats["failed"]
                if n % 25 == 0 or n == len(todo):
                    rate = (time.time() - t_start) / n
                    say(f"{stats['done']} done, {stats['failed']} failed of {len(todo)}; "
                        f"about {rate * (len(todo) - n) / 3600:.1f} h left")

    def on_signal(signum, _frame):
        if stop.is_set():
            return
        stop.set()
        with lock:
            for proc in running.values():
                try:
                    os.killpg(proc.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass
        say("stopping: running jobs interrupted (checkpoints stay in place)")

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, on_signal)
    threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.workers)]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        time.sleep(1)
    say(f"finished: {stats['done']} pairs done, {stats['failed']} failed"
        + (" (interrupted)" if stop.is_set() else ""))
    return 1 if stats["failed"] or stop.is_set() else 0


# ---------------------------------------------------------------- predict
def stage_cost(res: Path, label_turns: int) -> dict:
    """Measured cost of the stages of the scan and the equal-cost tracking length.

    The orbit stage (tracking to the feature horizon with the indicators) is what the
    prediction costs on top of the coarse pass; plain tracking of the same orbits to the
    label horizon is the labels stage. The equal-cost length prorates the labels stage
    linearly in turns: label_turns * (orbit seconds / label seconds), summed over the pairs
    with both. Start-up is left in both and the lost orbits make early turns dearer than
    late ones, so the length is, if anything, too long.
    """
    from henonda.progress import read_records

    sec = {}
    for rec in read_records(res):  # job records on disk, or in the HDF5 archive
        if rec.get("status") == "done" and rec.get("stage") in ("coarse", "orbits", "labels"):
            sec.setdefault(rec["id"], {})[rec["stage"]] = float(rec["seconds"])
    both = [v for v in sec.values() if "orbits" in v and "labels" in v]
    if not both:
        return {}
    tot = {st: sum(v.get(st, 0.0) for v in both) for st in ("coarse", "orbits", "labels")}
    return {"n_pairs": len(both),
            "seconds_per_pair": {st: round(tot[st] / len(both), 2) for st in tot},
            "core_hours": {st: round(tot[st] / 3600, 2) for st in tot},
            "feature_over_label_cost": round(tot["orbits"] / tot["labels"], 4),
            "equiv_turns": int(round(label_turns * tot["orbits"] / tot["labels"], -4))}


def da_at_turn(lab, turn: int) -> tuple:
    """Tracked pair DA (mean and minimum over angles) of a labels file at any turn."""
    from henonda.aggregate import connected_da, survives

    ang, r = np.asarray(lab["grid_angle_index"]), np.asarray(lab["grid_r"])
    alive = survives(np.asarray(lab["lost_turn"]), turn)
    da = []
    for k in np.unique(ang):
        m = ang == k
        order = np.argsort(r[m])
        da.append(float(connected_da(r[m][order], alive[m][order])))
    return float(np.mean(da)), float(np.min(da))


def predict(args) -> int:
    import pandas as pd
    import torch

    from henonda import io
    from henonda.aggregate import angular_da, survival_from_logits
    from henonda.dataset import TARGET_COLUMNS, load_lines, orbit_frame
    from henonda.models import survival
    from henonda.models.knob_regressor import tracked_angular_da
    from henonda.track import survival_edges

    root = Path(args.root).expanduser().resolve()
    res = results_dir(root)
    model = Path(args.model).expanduser().resolve()
    cfg = scan_config(root, args.preset)
    spec = json.loads((model / "dataset" / "transforms.json").read_text())
    spec.pop("_provenance", None)
    temps = np.asarray(json.loads((model / "aggregate" / "calibration.json").read_text())["temperatures"])
    pairs = pd.read_parquet(res / "pairs.parquet")
    have = [p for p in pairs.pair_id if io.exists(res / "labels" / f"{p}.npz")
            and io.exists(res / "orbits" / f"{p}.parquet")]
    if not have:
        raise SystemExit("no tracked pair yet")
    pairs = pairs[pairs.pair_id.isin(have)]
    # a point exactly on a low-order resonance has singular map features: leave it blank
    mf = io.read_table(res / "map_features.parquet").set_index("pair_id")
    plain = [c for c in spec["map"]["columns"] if c not in spec["map"]["mask_columns"]]
    singular = set(mf.index[~np.isfinite(mf[plain].to_numpy(float)).all(axis=1)])
    if singular & set(pairs.pair_id):
        say(f"{len(singular & set(pairs.pair_id))} pairs with singular map features are left out")
        pairs = pairs[~pairs.pair_id.isin(singular)]
    say(f"{len(pairs)} tracked pairs; model from {model}")

    cost = stage_cost(res, cfg.tracking.label_turns)
    equiv_turns = int(args.equiv_turns or cost.get("equiv_turns") or 0)
    if equiv_turns:
        say(f"equal-cost tracking length: {equiv_turns:,} turns"
            + ("" if args.equiv_turns else f" (orbit stage / labels stage = {cost['feature_over_label_cost']})"))
    edges = survival_edges(cfg)
    k = len(edges) - 1
    frames, short, equiv = [], {}, {}
    for _, row in pairs.iterrows():
        lab = io.read_npz(res / "labels" / f"{row.pair_id}.npz")
        frames.append(orbit_frame(row.to_dict(), io.read_table(res / "orbits" / f"{row.pair_id}.parquet"),
                                  lab, cfg.tracking.feature_turns, edges))
        turns = np.asarray(lab["da_turns"])
        at = int(np.argmin(np.abs(turns - cfg.tracking.feature_turns)))
        short[row.pair_id] = (float(np.asarray(lab["da_pair"])[at]),
                              float(np.nanmin(np.asarray(lab["da_angle"])[at])))
        if equiv_turns:
            equiv[row.pair_id] = da_at_turn(lab, equiv_turns)
    full = pd.concat(frames, ignore_index=True)
    targets = full[TARGET_COLUMNS + [f"surv_{i}" for i in range(k)]].copy()
    lines = load_lines(res, targets, spec)

    torch.set_num_threads(max(1, args.threads))
    t_start = time.time()
    members, _ = survival.train_ensemble(lines, None, cfg, log=say, model_dir=model / "models" / "survnet")
    if not all((model / "models" / "survnet" / f"member{m}.pt").exists()
               for m in range(cfg.train.net_ensemble)):
        raise SystemExit("the model folder does not hold every trained member: nothing may be trained here")
    logits = survival.ensemble_logits(members, lines)
    readout = args.readout or cfg.evaluate.da_readout
    da_pred = angular_da(lines.r, survival_from_logits(logits / temps), lines.early_lost,
                         readout)[:, -1]
    da_true = tracked_angular_da(lines)[:, -1]

    per_line = pd.DataFrame({"pair_id": lines.pair_id, "tracked": da_true, "predicted": da_pred})
    agg = per_line.groupby("pair_id").agg(
        da_tracked=("tracked", "mean"), da_tracked_min=("tracked", "min"),
        da_predicted=("predicted", "mean"), da_predicted_min=("predicted", "min")).reset_index()
    agg["da_short"] = agg.pair_id.map(lambda p: short[p][0])
    agg["da_short_min"] = agg.pair_id.map(lambda p: short[p][1])
    if equiv_turns:
        agg["da_equiv"] = agg.pair_id.map(lambda p: equiv[p][0])
        agg["da_equiv_min"] = agg.pair_id.map(lambda p: equiv[p][1])
    out = pairs[["pair_id", "qx", "qy", "eps"]].merge(agg, on="pair_id")
    if args.plain:
        out = out.merge(pd.read_parquet(Path(args.plain).expanduser())[["pair_id", "da_predicted"]]
                        .rename(columns={"da_predicted": "da_plain"}), on="pair_id")
    out.attrs = {}
    out.to_parquet(res / "scan_da.parquet", index=False)
    (res / "scan_da.json").write_text(json.dumps({
        "model": str(model), "n_pairs": int(len(out)), "label_turns": int(cfg.tracking.label_turns),
        "feature_turns": int(cfg.tracking.feature_turns), "equiv_turns": equiv_turns, "cost": cost,
        "da_readout": readout, "orbit_features": spec["orbit"]["columns"],
        "clip_to_train": bool(spec["orbit"].get("clip_to_train")), "model_label": args.label or None,
        "inference_seconds": round(time.time() - t_start, 1),
        "columns": {"da_short": "tracked pair DA (mean over angles) at the feature horizon",
                    "da_equiv": "tracked pair DA at equiv_turns, the plain tracking that costs as "
                                "much as the orbit stage",
                    "da_tracked": "tracked pair DA at the label horizon",
                    "da_predicted": "pair DA at the label horizon predicted by the survival network",
                    "*_min": "the same, minimum over angles"}}, indent=1) + "\n")
    say(f"wrote {res / 'scan_da.parquet'}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("design", "run", "predict"):
        p = sub.add_parser(name)
        p.add_argument("--root", required=True, help="folder of the scan (outside the study results)")
        p.add_argument("--preset", default="reduced", help="preset whose tracking settings are used")
        if name == "design":
            p.add_argument("--n-tunes", type=int, default=25, help="grid points per tune axis")
            p.add_argument("--eps", type=float, nargs="+", default=[0.0, 4.0, 16.0, 64.0])
        if name == "run":
            p.add_argument("--workers", type=int, default=1)
        if name == "predict":
            p.add_argument("--model", required=True, help="results directory of the training run")
            p.add_argument("--threads", type=int, default=4)
            p.add_argument("--readout", choices=["product", "runmin"],
                           help="DA read-out (default: evaluate.da_readout of the preset)")
            p.add_argument("--label", help="short name of the model for the figures")
            p.add_argument("--plain", help="pred_scan.parquet of a network trained on tracking data "
                                           "only (workflow/feature_ablation.py), added as da_plain")
            p.add_argument("--equiv-turns", type=int, default=0,
                           help="turns of the equal-cost tracking (default: from the measured stage times)")
    args = ap.parse_args(argv)
    return {"design": design, "run": run, "predict": predict}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
