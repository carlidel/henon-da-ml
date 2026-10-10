#!/usr/bin/env python
"""Which chaos indicators does the survival network need?

The survival network of the study is fed every indicator that the orbit stage
computes. The expensive ones need extra tracking: ``g`` displaced copies
(ghosts) of every orbit for FLI (1), SALI and GALI_2 (2), GALI_3 (3) and GALI_4
(4), and a backward pass for the reversibility error. This script retrains the
same network on subsets of the orbit features, with everything else unchanged
(data, splits, transforms, architecture, seeds, ensemble size), and compares
each subset with plain tracking of the same cost.

Cost model (tracking-dominated machine, in units of the plain tracking of the
orbits to the feature horizon): 1 for the reference orbits, which also gives
the orbit statistics and the in-line frequency analysis; ghosts and REM as
measured on a realistic lattice in docs/xtrack_chaos.md (1 ghost 1.91x,
4 ghosts 4.46x, linear in between; REM 1.9x for one horizon, so 0.9 per
backward turn). The equal-cost tracking length is cost * feature_turns.

    python workflow/feature_ablation.py list
    python workflow/feature_ablation.py run --model <results/preset of the training> \
        --out <folder> [--scan <tune scan root>] [--only NAME ...]
    python workflow/feature_ablation.py summary --out <folder>

``run`` is resumable (a finished subset is skipped, a member in training
restarts from its last epoch). Each subset folder has the layout that
``workflow/tune_scan.py predict --model`` reads. The subset is chosen on the
validation split only; the test split, the out-of-distribution groups and the
tune scan are reported, not used for the choice.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "workflow"))

SAMPLES = ("s0", "s1", "s2")
GROUPS = {
    "init": ["r", "alpha", "jx0", "jy0"],
    "stats": ["stat_rho_max_ratio", "stat_jx_relstd", "stat_jy_relstd", "stat_jx_maxmin",
              "stat_jy_maxmin"],
    "fma": ["qx", "qy", "tune_diffusion", "fma_valid", "res_dist", "res_order"],
    "rem": ["rem_h0", "rem_h1"],
    "fli": [f"{n}_{s}" for n in ("fli", "fli_n", "fli_birkhoff") for s in SAMPLES] + ["lyap_slope"],
    "sali": [f"{n}_{s}" for n in ("sali", "gali2") for s in SAMPLES],
    "gali3": [f"gali3_{s}" for s in SAMPLES],
    "gali4": [f"gali4_{s}" for s in SAMPLES],
}
GHOSTS = {"fli": 1, "sali": 2, "gali3": 3, "gali4": 4}
# docs/xtrack_chaos.md, realistic lattice, serial: time / one plain tracking of the references
GHOST_COST = {0: 0.0, 1: 0.91, 2: 1.76, 3: 2.61, 4: 3.46}
REM_COST_PER_BACK_TURN = 0.9
BASE = ["init", "stats"]
SUBSETS = {
    "plain": BASE,
    "fma": BASE + ["fma"],
    "rem": BASE + ["rem"],
    "fma+rem": BASE + ["fma", "rem"],
    "fli": BASE + ["fli"],
    "fma+fli": BASE + ["fma", "fli"],
    "fma+fli+rem": BASE + ["fma", "fli", "rem"],
    "fma+fli+sali": BASE + ["fma", "fli", "sali"],
    "fma+fli+sali+rem": BASE + ["fma", "fli", "sali", "rem"],
    "fma+fli+sali+gali3": BASE + ["fma", "fli", "sali", "gali3"],
    "tangent": BASE + ["fma", "fli", "sali", "gali3", "gali4"],
    "all": BASE + ["fma", "rem", "fli", "sali", "gali3", "gali4"],
}
LABELS = {"plain": "tracking data only", "fma": "FMA", "rem": "REM", "fli": "FLI",
          "tangent": "all tangent indicators", "all": "all indicators"}
SELECTION_TOLERANCE = 1.05  # cheapest subset within 5 % of the best validation error


def say(msg: str) -> None:
    print(f"[ablation {time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def subset_cost(name: str, feature_turns: int, rem_turns) -> dict:
    groups = SUBSETS[name]
    ghosts = max([GHOSTS[g] for g in groups if g in GHOSTS], default=0)
    rem = "rem" in groups
    cost = 1.0 + GHOST_COST[ghosts] + (REM_COST_PER_BACK_TURN * sum(rem_turns) / feature_turns if rem else 0.0)
    return {"groups": groups, "ghosts": ghosts, "rem": rem, "cost": round(cost, 2),
            "equiv_turns": int(round(cost * feature_turns, -2))}


def sub_spec(spec: dict, name: str) -> dict:
    """Transforms of the training restricted to the orbit columns of a subset."""
    want = {c for g in SUBSETS[name] for c in GROUPS[g]}
    orbit = spec["orbit"]
    keep = [i for i, c in enumerate(orbit["columns"]) if c in want]
    missing = want - set(orbit["columns"])
    if missing:
        raise SystemExit(f"{name}: columns not in the trained model: {sorted(missing)}")
    cols = [orbit["columns"][i] for i in keep]
    new = dict(spec)
    new["orbit"] = {"columns": cols, "mean": [orbit["mean"][i] for i in keep],
                    "std": [orbit["std"][i] for i in keep],
                    "mask_columns": [c for c in orbit["mask_columns"] if c in cols],
                    "log_floors": {c: v for c, v in orbit["log_floors"].items() if c in cols}}
    return new


# ---------------------------------------------------------------- DA and metrics
def tracked_da_at(lines, turn: float) -> np.ndarray:
    """Tracked connected angular DA (L,) at any turn from the loss times of the lines."""
    from henonda.aggregate import connected_da

    alive = (~lines.event.astype(bool)) | (lines.time >= turn)
    return connected_da(lines.r, alive & ~lines.early_lost)


def per_pair(lines, values: np.ndarray):
    import pandas as pd

    return pd.DataFrame({"pair_id": lines.pair_id, "v": values}).groupby("pair_id", sort=True).v.mean()


def metrics(true, est, threshold: float) -> dict:
    from scipy.stats import spearmanr

    true, est = np.asarray(true, float), np.asarray(est, float)
    err = est - true
    below = true < threshold
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.abs(err) / np.where(true > 0, true, np.nan)
    return {"n": int(len(true)), "mae": float(np.mean(np.abs(err))), "bias": float(np.mean(err)),
            "spearman": float(spearmanr(est, true)[0]) if len(true) > 2 else float("nan"),
            "median_rel": float(np.nanmedian(rel)), "p90_rel": float(np.nanquantile(rel, 0.9)),
            "n_below": int(below.sum()), "accepted_bad": int((below & (est >= threshold)).sum()),
            "rejected_good": int((~below & (est < threshold)).sum())}


def group_masks(lines) -> dict:
    out = {s: lines.split == s for s in ("val", "test")}
    out["ood"] = lines.split == "ood"
    for fam in sorted(set(lines.ood_family[lines.split == "ood"])):
        out[f"ood:{fam}"] = (lines.split == "ood") & (lines.ood_family == fam)
    return out


# ---------------------------------------------------------------- data
def study_frame(model: Path):
    import pandas as pd

    from henonda.dataset import load_frame

    targets = pd.read_parquet(model / "dataset" / "targets.parquet")
    say(f"loading the orbits of {targets.pair_id.nunique()} study pairs")
    return load_frame(model, targets)


def scan_frame(scan_root: Path, cfg, spec):
    """Merged orbit frame of the tune scan, built as workflow/tune_scan.py predict does."""
    import pandas as pd

    import tune_scan
    from henonda import io
    from henonda.dataset import TARGET_COLUMNS, load_frame, orbit_frame
    from henonda.track import survival_edges

    res = tune_scan.results_dir(scan_root)
    pairs = pd.read_parquet(res / "pairs.parquet")
    mf = io.read_table(res / "map_features.parquet").set_index("pair_id")
    plain = [c for c in spec["map"]["columns"] if c not in spec["map"]["mask_columns"]]
    singular = set(mf.index[~np.isfinite(mf[plain].to_numpy(float)).all(axis=1)])
    pairs = pairs[~pairs.pair_id.isin(singular)]
    edges = survival_edges(cfg)
    k = len(edges) - 1
    say(f"loading the orbits of {len(pairs)} scan points")
    frames = [orbit_frame(row.to_dict(), io.read_table(res / "orbits" / f"{row.pair_id}.parquet"),
                          io.read_npz(res / "labels" / f"{row.pair_id}.npz"),
                          cfg.tracking.feature_turns, edges) for _, row in pairs.iterrows()]
    targets = pd.concat(frames, ignore_index=True)[TARGET_COLUMNS + [f"surv_{i}" for i in range(k)]]
    return load_frame(res, targets), pairs[["pair_id", "qx", "qy", "eps"]]


# ---------------------------------------------------------------- run
def run(args) -> int:
    import pandas as pd
    import torch

    from henonda.aggregate import angular_da, fit_temperatures, survival_from_logits
    from henonda.config import load_config
    from henonda.dataset import build_lines
    from henonda.models import survival
    from henonda.models.knob_regressor import tracked_angular_da

    model = Path(args.model).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(REPO / "configs" / f"{args.preset}.yaml", overrides={"context": args.context})
    spec = json.loads((model / "dataset" / "transforms.json").read_text())
    spec.pop("_provenance", None)
    e6 = model / "report" / "E6.json"
    threshold = float(json.loads(e6.read_text())["records"][0]["threshold"]) if e6.exists() else 0.154
    t = cfg.tracking
    names = args.only or list(SUBSETS)
    todo = [n for n in names if not (out / n / "metrics.json").exists()]
    say(f"{len(names)} subsets, {len(todo)} to do: {', '.join(todo) or 'none'}")
    if not todo:
        return 0
    torch.set_num_threads(max(1, args.threads))

    frame = study_frame(model)
    scan = scan_frame(Path(args.scan).expanduser().resolve(), cfg, spec) if args.scan else None
    cost_grid = sorted({1.0, 18.0} | {round(c, 2) for c in np.arange(1.0, 6.01, 0.25)}
                       | {subset_cost(n, t.feature_turns, t.rem_turns)["cost"] for n in SUBSETS})

    for name in todo:
        cost = subset_cost(name, t.feature_turns, t.rem_turns)
        sub = sub_spec(spec, name)
        folder = out / name
        (folder / "dataset").mkdir(parents=True, exist_ok=True)
        (folder / "aggregate").mkdir(exist_ok=True)
        model_dir = folder / "models" / "survnet"
        model_dir.mkdir(parents=True, exist_ok=True)
        (folder / "dataset" / "transforms.json").write_text(json.dumps(sub, indent=1) + "\n")
        if args.models_from and not any(model_dir.glob("member*.pt")):  # same networks, other read-out
            for f in (Path(args.models_from).expanduser() / name / "models" / "survnet").glob("member*.pt"):
                shutil.copy2(f, model_dir / f.name)
        if name == "all" and not any(model_dir.glob("member*.pt")):
            for f in (model / "models" / "survnet").glob("member*.pt"):  # the study's own network
                shutil.copy2(f, model_dir / f.name)
        say(f"=== {name}: {len(sub['orbit']['columns'])} orbit features, {cost['ghosts']} ghosts, "
            f"REM {'yes' if cost['rem'] else 'no'}, cost {cost['cost']} "
            f"(= {cost['equiv_turns']:,} turns of plain tracking)")
        t0 = time.time()
        lines = build_lines(frame, sub)
        clip = None
        if args.clip:  # no input beyond the range it has in the training split
            tr = lines.split == "train"
            flat = lines.x_orbit[tr].reshape(-1, lines.x_orbit.shape[-1])
            clip = (flat.min(0), flat.max(0), lines.x_map[tr].min(0), lines.x_map[tr].max(0))
            lines.x_orbit = np.clip(lines.x_orbit, clip[0], clip[1])
            lines.x_map = np.clip(lines.x_map, clip[2], clip[3])
        members, histories = survival.train_ensemble(
            lines.subset(lines.split == "train"), lines.subset(lines.split == "val"), cfg, log=say,
            model_dir=model_dir)
        train_seconds = time.time() - t0
        logits = survival.ensemble_logits(members, lines)
        cal = lines.split == "cal"
        valid = ~lines.early_lost[cal]
        temps = fit_temperatures(logits[cal][valid], lines.bin_index[cal][valid],
                                 np.ones(valid.sum(), bool))
        (folder / "aggregate" / "calibration.json").write_text(
            json.dumps({"temperatures": np.asarray(temps).tolist()}) + "\n")
        da_pred = angular_da(lines.r, survival_from_logits(logits / temps), lines.early_lost,
                             args.readout)[:, -1]
        da_true = tracked_angular_da(lines)[:, -1]
        rec = {"name": name, **cost, "n_orbit_features": len(sub["orbit"]["columns"]),
               "readout": args.readout, "clip": bool(args.clip),
               "threshold": threshold, "train_seconds": round(train_seconds, 1),
               "best_val_loss": [float(np.min([h["val"] for h in hist])) if hist and "val" in hist[0]
                                 else None for hist in histories] if histories else None,
               "study": {}, "tracking": {}, "scan": {}, "scan_tracking": {}}
        pair_true, pair_pred = per_pair(lines, da_true), per_pair(lines, da_pred)
        for g, mask in group_masks(lines).items():
            ids = np.unique(lines.pair_id[mask])
            rec["study"][g] = {**metrics(pair_true[ids], pair_pred[ids], threshold),
                               "angular_mae": float(np.mean(np.abs(da_pred[mask] - da_true[mask])))}
        pd.DataFrame({"pair_id": pair_true.index, "da_tracked": pair_true.to_numpy(),
                      "da_predicted": pair_pred.to_numpy()}).merge(
            pd.DataFrame({"pair_id": lines.pair_id, "split": lines.split,
                          "ood_family": lines.ood_family}).drop_duplicates("pair_id"),
            on="pair_id").to_parquet(folder / "pred_study.parquet", index=False)
        if name == todo[0] or not (out / "tracking_study.json").exists():
            # plain tracking of every cost on the grid: the same for all subsets
            trk = {}
            for c in cost_grid:
                pt = per_pair(lines, tracked_da_at(lines, c * t.feature_turns))
                trk[str(c)] = {g: metrics(pair_true[np.unique(lines.pair_id[m])],
                                          pt[np.unique(lines.pair_id[m])], threshold)
                               for g, m in group_masks(lines).items()}
            (out / "tracking_study.json").write_text(json.dumps(trk, indent=1) + "\n")
        del lines, logits

        if scan is not None:
            sframe, spairs = scan
            sl = build_lines(sframe, sub)
            if clip is not None:
                sl.x_orbit = np.clip(sl.x_orbit, clip[0], clip[1])
                sl.x_map = np.clip(sl.x_map, clip[2], clip[3])
            slog = survival.ensemble_logits(members, sl)
            s_pred = per_pair(sl, angular_da(sl.r, survival_from_logits(slog / temps), sl.early_lost,
                                             args.readout)[:, -1])
            s_true = per_pair(sl, tracked_angular_da(sl)[:, -1])
            s_eq = per_pair(sl, tracked_da_at(sl, cost["equiv_turns"]))
            tab = spairs.merge(pd.DataFrame({"pair_id": s_true.index, "da_tracked": s_true.to_numpy(),
                                             "da_predicted": s_pred.to_numpy(),
                                             "da_equiv": s_eq.to_numpy()}), on="pair_id")
            tab.to_parquet(folder / "pred_scan.parquet", index=False)
            for eps, gdf in list(tab.groupby("eps")) + [("all", tab)]:
                key = f"eps={eps:g}" if eps != "all" else "all"
                rec["scan"][key] = metrics(gdf.da_tracked, gdf.da_predicted, threshold)
                rec["scan_tracking"][key] = metrics(gdf.da_tracked, gdf.da_equiv, threshold)
            if not (out / "tracking_scan.json").exists():
                trk = {}
                for c in cost_grid:
                    pt = per_pair(sl, tracked_da_at(sl, c * t.feature_turns))
                    cur = spairs.merge(pd.DataFrame({"pair_id": pt.index, "v": pt.to_numpy(),
                                                     "t": s_true.reindex(pt.index).to_numpy()}),
                                       on="pair_id")
                    trk[str(c)] = {(f"eps={e:g}" if e != "all" else "all"): metrics(g.t, g.v, threshold)
                                   for e, g in list(cur.groupby("eps")) + [("all", cur)]}
                (out / "tracking_scan.json").write_text(json.dumps(trk, indent=1) + "\n")
            del sl, slog
        (folder / "metrics.json").write_text(json.dumps(rec, indent=1) + "\n")
        v, te = rec["study"]["val"], rec["study"]["test"]
        say(f"{name}: validation MAE {v['mae']:.4f} (rank {v['spearman']:.3f}), test MAE {te['mae']:.4f}"
            + (f", scan MAE {rec['scan']['all']['mae']:.4f} against {rec['scan_tracking']['all']['mae']:.4f} "
               f"for tracking of equal cost" if rec["scan"] else "") + f"; {train_seconds / 60:.1f} min")
        del members
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    say("all subsets done")
    return summary(args)


# ---------------------------------------------------------------- summary
def summary(args) -> int:
    out = Path(args.out).expanduser().resolve()
    recs = [json.loads(f.read_text()) for f in sorted(out.glob("*/metrics.json"))]
    if not recs:
        raise SystemExit("no finished subset")
    recs.sort(key=lambda r: (r["cost"], r["study"]["val"]["mae"]))
    best = min(r["study"]["val"]["mae"] for r in recs)
    ok = [r for r in recs if r["study"]["val"]["mae"] <= SELECTION_TOLERANCE * best]
    chosen = min(ok, key=lambda r: (r["cost"], r["study"]["val"]["mae"]))
    rule = (f"cheapest subset whose validation pair-DA error is within "
            f"{(SELECTION_TOLERANCE - 1) * 100:.0f} % of the best one")
    if getattr(args, "choose", None):  # a choice made outside the rule, recorded as such
        by_rule = chosen["name"]
        chosen = next(r for r in recs if r["name"] == args.choose)
        rule = f"chosen by hand ({args.why or 'no reason given'}); the 5 % rule gives {by_rule}"
    full = next((r for r in recs if r["name"] == "all"), None)
    result = {"rule": rule,
              "best_validation_mae": best, "chosen": chosen["name"],
              "chosen_cost": chosen["cost"], "chosen_equiv_turns": chosen["equiv_turns"],
              "full_cost": full["cost"] if full else None, "subsets": recs}
    for name in ("tracking_study", "tracking_scan"):
        f = out / f"{name}.json"
        if f.exists():
            result[name] = json.loads(f.read_text())
    (out / "ablation.json").write_text(json.dumps(result, indent=1) + "\n")
    if getattr(args, "scan", None) and (out / chosen["name"] / "pred_scan.parquet").exists():
        chosen_scan_table(out, chosen, Path(args.scan).expanduser().resolve())
    print(f"{'subset':22s} {'cost':>5s} {'turns':>8s} {'val MAE':>8s} {'test MAE':>8s} {'test rho':>8s}"
          f" {'ood MAE':>8s} {'scan MAE':>8s} {'eq-cost':>8s}")
    for r in recs:
        s = r["study"]
        sc = r["scan"].get("all", {}).get("mae", float("nan"))
        st = r["scan_tracking"].get("all", {}).get("mae", float("nan"))
        print(f"{r['name']:22s} {r['cost']:5.2f} {r['equiv_turns']:8,d} {s['val']['mae']:8.4f} "
              f"{s['test']['mae']:8.4f} {s['test']['spearman']:8.3f} {s['ood']['mae']:8.4f} {sc:8.4f} "
              f"{st:8.4f}" + ("   <- chosen" if r is chosen else ""))
    print(f"rule: {result['rule']}")
    return 0


def chosen_scan_table(out: Path, chosen: dict, scan_root: Path) -> None:
    """Scan table of the chosen subset in the format of workflow/tune_scan.py predict, so
    that report/tools/make_figures.py --tune-scan draws the scan figures for it."""
    import pandas as pd

    import tune_scan

    res = tune_scan.results_dir(scan_root)
    base = pd.read_parquet(res / "scan_da.parquet")
    cur = pd.read_parquet(out / chosen["name"] / "pred_scan.parquet")
    keep = [c for c in base.columns if c not in ("da_predicted", "da_predicted_min", "da_equiv",
                                                 "da_equiv_min")]
    tab = base[keep].merge(cur[["pair_id", "da_predicted", "da_equiv"]], on="pair_id")
    plain = out / "plain" / "pred_scan.parquet"
    if plain.exists() and chosen["name"] != "plain":  # the network without any indicator
        tab = tab.merge(pd.read_parquet(plain)[["pair_id", "da_predicted"]]
                        .rename(columns={"da_predicted": "da_plain"}), on="pair_id")
    folder = out / "chosen_scan"
    folder.mkdir(exist_ok=True)
    tab.to_parquet(folder / "scan_da.parquet", index=False)
    shutil.copy2(res / "scan.json", folder / "scan.json")
    info = json.loads((res / "scan_da.json").read_text())
    info.update(model=str(out / chosen["name"]), equiv_turns=chosen["equiv_turns"],
                model_label=LABELS.get(chosen["name"], " + ".join(
                    LABELS.get(g, g.upper()) for g in chosen["name"].split("+"))),
                cost={"model": "tracking-dominated machine, docs/xtrack_chaos.md",
                      "cost": chosen["cost"], "subset": chosen["name"]})
    (folder / "scan_da.json").write_text(json.dumps(info, indent=1) + "\n")


def list_subsets(args) -> int:
    from henonda.config import load_config

    t = load_config(REPO / "configs" / f"{args.preset}.yaml").tracking
    for name in SUBSETS:
        c = subset_cost(name, t.feature_turns, t.rem_turns)
        n = sum(len(GROUPS[g]) for g in c["groups"])
        print(f"{name:22s} {n:3d} features  {c['ghosts']} ghosts  REM {'yes' if c['rem'] else 'no ':3s} "
              f"cost {c['cost']:.2f}  = {c['equiv_turns']:,} turns")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("list", "run", "summary"):
        p = sub.add_parser(name)
        p.add_argument("--preset", default="reduced")
        if name != "list":
            p.add_argument("--out", required=True, help="folder of the ablation (outside the study results)")
        if name == "summary":
            p.add_argument("--scan", help="root of the tune scan, to write the chosen subset's scan table")
            p.add_argument("--choose", choices=list(SUBSETS), help="override the selection rule")
            p.add_argument("--why", help="reason of the override, recorded in ablation.json")
        if name == "run":
            p.add_argument("--model", required=True, help="results directory of the training run")
            p.add_argument("--scan", help="root of a tune scan to evaluate on (inspection only)")
            p.add_argument("--only", nargs="+", choices=list(SUBSETS))
            p.add_argument("--context", default="cupy", choices=["cpu", "cupy"])
            p.add_argument("--threads", type=int, default=4)
            p.add_argument("--readout", default="product", choices=["product", "runmin"],
                           help="how survival probabilities become a DA (henonda.aggregate.connected_da)")
            p.add_argument("--clip", action="store_true",
                           help="clip every input to the range it has in the training split")
            p.add_argument("--models-from", help="folder of a previous run whose trained networks are reused")
    args = ap.parse_args(argv)
    return {"list": list_subsets, "run": run, "summary": summary}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
