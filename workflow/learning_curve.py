#!/usr/bin/env python
"""Learning curve of the survival network: how the error falls with the number
of training configurations.

The study trained on 280 configurations (4 error seeds each, 1,120 pairs). This
script retrains the same network (study loss, FMA + statistics features,
inputs clipped to the training range, running-minimum read-out: the analysis
of the final report) on random subsets of the training configurations and
evaluates every size on the fixed validation, test and out-of-distribution
splits and on the tune scan. Nothing is generated: the data are those of the
``reduced`` preset.

    python workflow/learning_curve.py run --model results/reduced \
        --features ~/.cache/henonda/ablation/fma --out ~/.cache/henonda/learning-curve \
        --scan results --clip [--sizes 20 40 80 140 200 280] [--draws 3 3 2 2 1 1] [--members 5]
    python workflow/learning_curve.py summary --out ~/.cache/henonda/learning-curve \
        [--figure docs/hllhc_extension/figures/learning-curve.pdf] [--markdown ...]

Metrics per training: pair-DA error (mean over the 22 angles of the angular
DA, read with the running minimum) on validation, test, OOD and the scan;
angular (per-line) DA error on test; integrated Brier score and time-dependent
concordance of the per-orbit survival on test (temperature-scaled on the
calibration split, as in the study). Several random draws of the subset show
the scatter due to which configurations are chosen; the members of each
ensemble show the scatter between trainings.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "workflow"))

VARIANT = "product"  # the study's loss; read out with the running minimum
READOUT = "runmin"


def say(msg: str) -> None:
    print(f"[learning-curve {time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def load_everything(args):
    import feature_ablation as fa
    from henonda.config import load_config
    from henonda.dataset import build_lines

    model = Path(args.model).expanduser().resolve()
    feat = Path(args.features).expanduser().resolve()
    cfg = load_config(REPO / "configs" / f"{args.preset}.yaml", overrides={"context": args.context})
    full_spec = json.loads((model / "dataset" / "transforms.json").read_text())
    full_spec.pop("_provenance", None)
    sub = json.loads((feat / "dataset" / "transforms.json").read_text())
    e6 = model / "report" / "E6.json"
    threshold = float(json.loads(e6.read_text())["records"][0]["threshold"]) if e6.exists() else 0.154
    lines = build_lines(fa.study_frame(model), sub)
    clip = None
    if args.clip:
        tr = lines.split == "train"
        clip = (lines.x_orbit[tr].reshape(-1, lines.x_orbit.shape[-1]).min(0),
                lines.x_orbit[tr].reshape(-1, lines.x_orbit.shape[-1]).max(0),
                lines.x_map[tr].min(0), lines.x_map[tr].max(0))
        lines.x_orbit = np.clip(lines.x_orbit, clip[0], clip[1])
        lines.x_map = np.clip(lines.x_map, clip[2], clip[3])
    groups = fa.group_masks(lines)
    groups["cal"] = lines.split == "cal"
    scan = None
    if args.scan:
        sframe, spairs = fa.scan_frame(Path(args.scan).expanduser().resolve(), cfg, full_spec)
        sl = build_lines(sframe, sub)
        if clip is not None:
            sl.x_orbit = np.clip(sl.x_orbit, clip[0], clip[1])
            sl.x_map = np.clip(sl.x_map, clip[2], clip[3])
        eps = spairs.set_index("pair_id").eps.reindex(sl.pair_id).to_numpy()
        sgroups = {f"eps={e:g}": eps == e for e in sorted(set(eps))} | {"all": np.ones(len(eps), bool)}
        scan = (sl, sgroups)
        del sframe
    return cfg, sub, threshold, lines, groups, scan


def orbit_level(logits, lines, mask, temps, spec) -> dict:
    """Integrated Brier score and concordance of the calibrated survival on ``mask``."""
    from henonda.aggregate import survival_from_logits
    from henonda.evaluate import integrated_brier, td_concordance

    lg = logits / temps if temps is not None else logits
    s = survival_from_logits(lg)
    ok = mask[:, None] & ~lines.early_lost
    sp, st = s[ok], lines.surv[ok]
    return {"ibs": integrated_brier(sp, st, spec["horizons"]),
            "concordance": td_concordance(sp, lines.time[ok], lines.event[ok], np.asarray(spec["edges"]))}


def evaluate_training(members, lines, groups, scan, threshold, spec) -> dict:
    import feature_ablation as fa
    import readout_study as rs
    from henonda.aggregate import fit_temperatures
    from henonda.models import survival
    from henonda.models.knob_regressor import tracked_angular_da

    member_logits = [survival.predict_logits(m, lines) for m in members]
    logits = np.mean(member_logits, axis=0)
    cal = lines.split == "cal"
    ok = ~lines.early_lost[cal]
    temps = fit_temperatures(logits[cal][ok], lines.bin_index[cal][ok], np.ones(ok.sum(), bool))
    true = tracked_angular_da(lines)[:, -1]
    pair_true = fa.per_pair(lines, true)
    da = rs.readouts(VARIANT, logits, lines, temps)[READOUT]
    each = [rs.readouts(VARIANT, lg, lines, temps)[READOUT] for lg in member_logits]
    rec = {"study": {}, "angular": {}, "orbit": {}, "scan": {}}
    pair = fa.per_pair(lines, da)
    for g, mask in groups.items():
        ids = np.unique(lines.pair_id[mask])
        met = fa.metrics(pair_true[ids], pair[ids], threshold)
        single = [fa.metrics(pair_true[ids], fa.per_pair(lines, e)[ids], threshold)["mae"] for e in each]
        met["member_mae_mean"], met["member_mae_std"] = float(np.mean(single)), float(np.std(single, ddof=1))
        rec["study"][g] = met
        rec["angular"][g] = {"mae": float(np.mean(np.abs(da[mask] - true[mask]))),
                             "bias": float(np.mean(da[mask] - true[mask]))}
        if g in ("val", "test", "ood"):
            rec["orbit"][g] = orbit_level(logits, lines, mask, temps, spec)
    if scan is not None:
        sl, sgroups = scan
        slog = np.mean([survival.predict_logits(m, sl) for m in members], axis=0)
        strue = fa.per_pair(sl, tracked_angular_da(sl)[:, -1])
        sda = fa.per_pair(sl, rs.readouts(VARIANT, slog, sl, temps)[READOUT])
        for g, mask in sgroups.items():
            ids = np.unique(sl.pair_id[mask])
            rec["scan"][g] = fa.metrics(strue[ids], sda[ids], threshold)
    rec["temperatures"] = np.asarray(temps).tolist()
    return rec


def run(args) -> int:
    import torch

    import readout_study as rs
    from henonda.models.survival import SurvivalNet, TrainConfig, device_for, tensors

    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg, sub, threshold, lines, groups, scan = load_everything(args)
    device = device_for(cfg.context)
    torch.set_num_threads(max(1, args.threads))
    train_mask = lines.split == "train"
    val = lines.subset(lines.split == "val")
    all_cfgs = np.array(sorted(set(lines.config_id[train_mask])))
    say(f"{len(all_cfgs)} training configurations, {int(train_mask.sum())} training lines; sizes "
        f"{args.sizes}, draws {args.draws}, {args.members} members, {args.epochs or cfg.train.net_epochs} epochs")
    for n, n_draws in zip(args.sizes, args.draws):
        for d in range(n_draws):
            tag = f"n{n:03d}_d{d}"
            folder = out / tag
            if (folder / "metrics.json").exists():
                say(f"{tag}: done")
                continue
            folder.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng([cfg.global_seed, n, d])
            chosen = all_cfgs if n >= len(all_cfgs) else np.sort(rng.choice(all_cfgs, n, replace=False))
            train = lines.subset(train_mask & np.isin(lines.config_id, chosen))
            members, t0 = [], time.time()
            for m in range(args.members):
                tc = TrainConfig.from_study(cfg, seed=cfg.train.seed + m)
                if args.epochs:
                    tc.epochs = args.epochs
                done = folder / f"member{m}.pt"
                if done.exists():
                    saved = torch.load(done, map_location=device, weights_only=False)
                    t = tensors(train.subset(slice(0, 1)))
                    model = SurvivalNet(t["x_orbit"].shape[-1], t["x_map"].shape[-1], t["x_orbit"].shape[1],
                                        t["surv"].shape[-1], tc.d_model, tc.heads, tc.layers, tc.dropout).to(device)
                    model.load_state_dict(saved["state"])
                    model.eval()
                else:
                    model, hist = rs.train_member(VARIANT, train, val, tc, device, f"{tag} member {m + 1}")
                    torch.save({"state": model.state_dict(), "history": hist}, done)
                members.append(model)
            rec = {"n_configs": int(len(chosen)), "n_pairs": int(len(set(train.pair_id))),
                   "n_lines": int(len(train)), "draw": d, "members": args.members,
                   "configs": [str(c) for c in chosen], "train_seconds": round(time.time() - t0, 1),
                   "threshold": threshold, "features": Path(args.features).name, "clip": bool(args.clip)}
            rec.update(evaluate_training(members, lines, groups, scan, threshold, sub))
            (folder / "metrics.json").write_text(json.dumps(rec, indent=1) + "\n")
            s = rec["study"]
            say(f"{tag}: pair-DA MAE val {s['val']['mae']:.4f} test {s['test']['mae']:.4f} "
                f"ood {s['ood']['mae']:.4f}" + (f" scan {rec['scan']['all']['mae']:.4f}" if rec["scan"] else "")
                + f"; test IBS {rec['orbit']['test']['ibs']:.4f} C {rec['orbit']['test']['concordance']:.3f}"
                f"; {rec['train_seconds']:.0f} s")
            del members
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return summary(args)


def summary(args) -> int:
    out = Path(args.out).expanduser().resolve()
    recs = [json.loads(f.read_text()) for f in sorted(out.glob("n*_d*/metrics.json"))]
    if not recs:
        raise SystemExit("no finished training")
    sizes = sorted(set(r["n_configs"] for r in recs))

    def agg(key_fn):
        rows = {}
        for n in sizes:
            vals = [key_fn(r) for r in recs if r["n_configs"] == n]
            rows[n] = (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, len(vals))
        return rows

    cols = {
        "pair-DA MAE val": agg(lambda r: r["study"]["val"]["mae"]),
        "pair-DA MAE test": agg(lambda r: r["study"]["test"]["mae"]),
        "pair-DA MAE ood": agg(lambda r: r["study"]["ood"]["mae"]),
        "angular-DA MAE test": agg(lambda r: r["angular"]["test"]["mae"]),
        "test IBS": agg(lambda r: r["orbit"]["test"]["ibs"]),
        "test concordance": agg(lambda r: r["orbit"]["test"]["concordance"]),
        "Spearman test": agg(lambda r: r["study"]["test"]["spearman"]),
        "accepted bad test": agg(lambda r: r["study"]["test"]["accepted_bad"]),
    }
    if recs[0]["scan"]:
        cols["pair-DA MAE scan"] = agg(lambda r: r["scan"]["all"]["mae"])
        cols["scan accepted bad"] = agg(lambda r: r["scan"]["all"]["accepted_bad"])
    members_std = agg(lambda r: r["study"]["test"]["member_mae_std"])
    lines = ["| configurations | pairs | draws | " + " | ".join(cols) + " | member scatter (test) |",
             "| --- | --- | --- | " + " | ".join("---" for _ in cols) + " | --- |"]
    for n in sizes:
        pairs = next(r["n_pairs"] for r in recs if r["n_configs"] == n)
        cells = []
        for name, rows in cols.items():
            m, s, k = rows[n]
            fmt = "{:.0f}" if "accepted" in name else ("{:.3f}" if "concordance" in name or "Spearman" in name else "{:.4f}")
            cells.append(fmt.format(m) + (f" ± {fmt.format(s)}" if k > 1 and s > 0 else ""))
        lines.append(f"| {n} | {pairs} | {cols['pair-DA MAE test'][n][2]} | " + " | ".join(cells)
                     + f" | {members_std[n][0]:.4f} |")
    # log-log slope of the test error between consecutive sizes and overall
    x = np.log(np.array(sizes, float))
    y = np.log(np.array([cols["pair-DA MAE test"][n][0] for n in sizes]))
    slope = float(np.polyfit(x, y, 1)[0]) if len(sizes) > 1 else float("nan")
    ys = np.log(np.array([cols["pair-DA MAE scan"][n][0] for n in sizes])) if "pair-DA MAE scan" in cols else None
    slope_scan = float(np.polyfit(x, ys, 1)[0]) if ys is not None and len(sizes) > 1 else float("nan")
    text = ("# Learning curve of the survival network\n\n"
            f"Study loss, features `{recs[0]['features']}`, inputs clipped: {recs[0]['clip']}, "
            f"running-minimum read-out, {recs[0]['members']} members per ensemble; subsets of the 280 "
            "training configurations (all 4 error seeds of a chosen configuration), fixed validation, "
            "calibration, test and OOD splits and the 2,500-point tune scan. Mean ± std over the random "
            "draws of the subset.\n\n" + "\n".join(lines)
            + f"\n\nLog-log slope of the test pair-DA error against the number of configurations: {slope:.2f}"
            + (f"; on the tune scan: {slope_scan:.2f}" if ys is not None else "") + ".\n")
    (out / "summary.md").write_text(text)
    print(text)
    if getattr(args, "markdown", None):
        Path(args.markdown).expanduser().write_text(text)
    if getattr(args, "figure", None):
        figure(recs, sizes, cols, Path(args.figure).expanduser())
    return 0


def figure(recs, sizes, cols, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
    ax = axes[0]
    for name, color in (("pair-DA MAE test", "#b2182b"), ("pair-DA MAE ood", "#ef8a62"),
                        ("pair-DA MAE scan", "#67001f"), ("pair-DA MAE val", "#999999")):
        if name not in cols:
            continue
        m = [cols[name][n][0] for n in sizes]
        s = [cols[name][n][1] for n in sizes]
        ax.errorbar(sizes, m, yerr=s, marker="o", ms=4, color=color, label=name.replace("pair-DA MAE ", ""),
                    capsize=2, lw=1.2)
    for r in recs:  # single draws
        ax.plot(r["n_configs"], r["study"]["test"]["mae"], ".", color="#b2182b", alpha=0.35, ms=5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("training configurations")
    ax.set_ylabel("pair DA error at $10^6$ turns")
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(n) for n in sizes])
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("DA (mean over angles)", fontsize=10)
    ax = axes[1]
    ax.errorbar(sizes, [cols["test IBS"][n][0] for n in sizes], yerr=[cols["test IBS"][n][1] for n in sizes],
                marker="o", ms=4, color="#2166ac", capsize=2, lw=1.2)
    ax.set_xscale("log")
    ax.set_xlabel("training configurations")
    ax.set_ylabel("integrated Brier score (test)")
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(n) for n in sizes])
    ax.set_title("orbit survival", fontsize=10)
    ax = axes[2]
    ax.errorbar(sizes, [cols["test concordance"][n][0] for n in sizes],
                yerr=[cols["test concordance"][n][1] for n in sizes], marker="o", ms=4, color="#2166ac",
                capsize=2, lw=1.2)
    ax.set_xscale("log")
    ax.set_xlabel("training configurations")
    ax.set_ylabel("concordance (test)")
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(n) for n in sizes])
    ax.set_title("orbit ranking", fontsize=10)
    from matplotlib.ticker import NullFormatter, NullLocator

    for a in axes:
        a.grid(alpha=0.3, which="major")
        a.xaxis.set_minor_locator(NullLocator())
        a.xaxis.set_minor_formatter(NullFormatter())
        a.yaxis.set_minor_formatter(NullFormatter())
    fig.tight_layout()
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("run", "summary"):
        p = sub.add_parser(name)
        p.add_argument("--preset", default="reduced")
        p.add_argument("--out", required=True)
        p.add_argument("--figure")
        p.add_argument("--markdown")
        if name == "run":
            p.add_argument("--model", required=True)
            p.add_argument("--features", required=True)
            p.add_argument("--scan")
            p.add_argument("--clip", action="store_true")
            p.add_argument("--sizes", nargs="+", type=int, default=[20, 40, 80, 140, 200, 280])
            p.add_argument("--draws", nargs="+", type=int, default=[3, 3, 2, 2, 1, 1])
            p.add_argument("--members", type=int, default=5)
            p.add_argument("--epochs", type=int, default=0, help="override (quick tests)")
            p.add_argument("--context", default="cupy", choices=["cpu", "cupy"])
            p.add_argument("--threads", type=int, default=4)
    args = ap.parse_args(argv)
    if args.command == "run" and len(args.draws) != len(args.sizes):
        raise SystemExit("--draws must have one entry per size")
    return {"run": run, "summary": summary}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
