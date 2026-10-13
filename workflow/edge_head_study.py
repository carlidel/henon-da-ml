#!/usr/bin/env python
"""The edge-position formulation as the DA head, with and without the survival head.

The read-out study (workflow/readout_study.py) found that a network predicting,
for every horizon, a categorical distribution of the position of the edge of
the connected stable region along a radial line ("edge") had the lowest
validation error of the pair DA, but it gives up the per-orbit survival
probabilities on which E1, E2, the calibration and the time head rest. This
script compares, on the data of the final report (FMA + statistics features,
inputs clipped to the training range):

    product   the study's network and loss, DA read with the running minimum (reference)
    edge      the edge formulation alone (cross-entropy + lambda * DA error), DA = median or
              expectation of the edge distribution
    hybrid    one network with two heads: K hazard logits trained with the survival
              likelihood, and K edge scores trained with the cross-entropy; the DA is read
              from the edge head, the survival from the hazard head

and evaluates every combination at the line (angle) level, the pair level
(mean over angles) and on the 2,500-point tune scan: error, bias, rank
correlation, points on the wrong side of the threshold, split-conformal 90 %
intervals (coverage and width) and, for the edge distributions, their own
5-95 % intervals; acceptance with the lower conformal bound as the margin;
orbit-level Brier score and concordance where a hazard head exists.

    python workflow/edge_head_study.py run --model results/reduced \
        --features ~/.cache/henonda/ablation/fma --out ~/.cache/henonda/edge-head \
        --scan results --clip --models-from ~/.cache/henonda/readout-clip-fma
    python workflow/edge_head_study.py summary --out ~/.cache/henonda/edge-head [--markdown ...] [--figure ...]
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "workflow"))

VARIANTS = ("product", "edge", "hybrid")


def say(msg: str) -> None:
    print(f"[edge-head {time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- losses
def split_logits(variant: str, logits):
    """(hazard logits or None, edge scores or None)."""
    if variant == "product":
        return logits, None
    if variant == "edge":
        return None, logits
    k = logits.shape[-1] // 2
    return logits[..., :k], logits[..., k:]


def n_out(variant: str, k: int) -> int:
    return 2 * k if variant == "hybrid" else k


def loss_fn(variant: str, model, batch, lam: float):
    import torch
    import torch.nn.functional as F

    import readout_study as rs
    from henonda.models.survival import connected_da_torch, survival_from_logits, survival_nll

    out = model(batch["x_orbit"], batch["x_map"], batch["valid"])
    hz, ed = split_logits(variant, out)
    valid, r = batch["valid"], batch["r"]
    vf = valid.to(out.dtype)
    scale = r[:, -1:].clamp(min=1e-12)
    s_true = batch["surv"] * vf[..., None]
    da_true = connected_da_torch(r, s_true)
    total = 0.0
    if hz is not None:
        total = total + survival_nll(hz, batch["bin"], valid)
        if variant == "product":
            s_pred = survival_from_logits(hz) * vf[..., None]
            total = total + lam * ((connected_da_torch(r, s_pred) - da_true) / scale).pow(2).mean()
    if ed is not None:
        scores = rs.edge_scores(ed, vf)
        n_true = torch.cumprod(s_true, dim=1).sum(dim=1).round().long()
        ce = F.cross_entropy(scores, n_true)
        da_pred = (torch.softmax(scores, dim=1)[:, 1:] * r[..., None]).sum(dim=1)
        total = total + ce + lam * ((da_pred - da_true) / scale).pow(2).mean()
    return total


def train_member(variant: str, train, val, tc, device, label: str):
    import torch

    from henonda.models.survival import SurvivalNet, tensors

    torch.manual_seed(tc.seed)
    gen = np.random.default_rng(tc.seed)
    tr, va = tensors(train, device), tensors(val, device)
    n, n_r, f = tr["x_orbit"].shape
    k = tr["surv"].shape[-1]
    model = SurvivalNet(f, tr["x_map"].shape[1], n_r, n_out(variant, k), tc.d_model, tc.heads, tc.layers,
                        tc.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    steps = max(1, math.ceil(n / tc.batch_lines))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc.epochs * steps)
    best, best_state, history = math.inf, None, []
    t0 = time.time()
    for epoch in range(tc.epochs):
        model.train()
        perm = gen.permutation(n)
        for s in range(steps):
            idx = torch.as_tensor(perm[s * tc.batch_lines:(s + 1) * tc.batch_lines], device=device)
            loss = loss_fn(variant, model, {kk: v[idx] for kk, v in tr.items()}, tc.lambda_da)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            tl = loss_fn(variant, model, tr, tc.lambda_da).item()
            vl = loss_fn(variant, model, va, tc.lambda_da).item()
        history.append({"epoch": epoch, "train": tl, "val": vl})
        if vl < best:
            best, best_state = vl, {kk: v.detach().clone() for kk, v in model.state_dict().items()}
        if (epoch + 1) % 10 == 0:
            say(f"{label}: epoch {epoch + 1}/{tc.epochs} train {tl:.5f} val {vl:.5f} (best {best:.5f}), "
                f"{(time.time() - t0) / (epoch + 1):.1f} s/epoch")
    model.load_state_dict(best_state)
    model.eval()
    return model, history


def ensemble(variant: str, lines, cfg, model_dir: Path, device: str, epochs: int = 0):
    import torch

    from henonda.models.survival import SurvivalNet, TrainConfig, tensors

    train, val = lines.subset(lines.split == "train"), lines.subset(lines.split == "val")
    k = lines.surv.shape[-1]
    members = []
    for m in range(cfg.train.net_ensemble):
        tc = TrainConfig.from_study(cfg, seed=cfg.train.seed + m)
        if epochs:
            tc.epochs = epochs
        done = model_dir / f"member{m}.pt"
        if done.exists():
            saved = torch.load(done, map_location=device, weights_only=False)
            t = tensors(train.subset(slice(0, 1)))
            model = SurvivalNet(t["x_orbit"].shape[-1], t["x_map"].shape[-1], t["x_orbit"].shape[1],
                                n_out(variant, k), tc.d_model, tc.heads, tc.layers, tc.dropout).to(device)
            model.load_state_dict(saved["state"])
            model.eval()
            say(f"{variant} member {m + 1}: loaded {done.name}")
        else:
            model, hist = train_member(variant, train, val, tc, device, f"{variant} member {m + 1}")
            torch.save({"state": model.state_dict(), "history": hist, "variant": variant}, done)
        members.append(model)
    return members


# ---------------------------------------------------------------- read-outs
def edge_distribution(ed_logits, lines):
    """Probabilities (L, R + 1) of 'j connected orbits survive' at the label horizon and the
    radii (L, R + 1) they map to (0 for j = 0)."""
    z = ed_logits[..., -1].astype(float)
    allowed = np.cumprod(~lines.early_lost, axis=1) > 0
    z = np.where(allowed, z, -np.inf)
    sc = np.concatenate([np.zeros_like(z[:, :1]), z], axis=1)
    sc -= sc.max(axis=1, keepdims=True)
    p = np.exp(sc)
    p /= p.sum(axis=1, keepdims=True)
    rr = np.concatenate([np.zeros_like(lines.r[:, :1]), lines.r], axis=1)
    return p, rr


def quantile_of(p, rr, q):
    return rr[np.arange(len(rr)), (np.cumsum(p, axis=1) >= q).argmax(axis=1)]


def readouts(variant: str, logits: np.ndarray, lines, temps=None) -> dict:
    """{read-out name: (angular DA (L,), lower (L,) or None, upper (L,) or None)}."""
    from henonda.aggregate import survival_from_logits

    hz, ed = split_logits(variant, logits)
    out = {}
    if hz is not None:
        lg = hz / temps if temps is not None else hz
        s = np.where(lines.early_lost, 0.0, survival_from_logits(lg)[..., -1])
        dr = np.diff(lines.r, axis=-1, prepend=0.0)
        out["runmin"] = (np.sum(dr * np.minimum.accumulate(s, axis=-1), axis=-1), None, None)
    if ed is not None:
        p, rr = edge_distribution(ed, lines)
        lo, hi = quantile_of(p, rr, 0.05), quantile_of(p, rr, 0.95)
        out["edge-median"] = (quantile_of(p, rr, 0.5), lo, hi)
        out["edge-expect"] = ((p * rr).sum(axis=1), lo, hi)
    return out


def level_metrics(true, est, threshold, q=None, lo=None, hi=None) -> dict:
    import feature_ablation as fa

    met = fa.metrics(true, est, threshold)
    if q is not None:
        covered = np.abs(est - true) <= q
        met["conformal_q"] = float(q)
        met["coverage"] = float(np.mean(covered))
        below = true < threshold
        accept = (est - q) >= threshold  # acceptance with the lower bound as the margin
        met["margin_accepted_bad"] = int((below & accept).sum())
        met["margin_rejected_good"] = int((~below & ~accept).sum())
    if lo is not None:
        met["own_interval_coverage"] = float(np.mean((true >= lo) & (true <= hi)))
        met["own_interval_width"] = float(np.mean(hi - lo))
    return met


def evaluate(variant, members, lines, groups, scan, threshold, spec) -> dict:
    import feature_ablation as fa
    from henonda.aggregate import conformal_quantile, fit_temperatures
    from henonda.evaluate import integrated_brier, td_concordance
    from henonda.models import survival
    from henonda.models.knob_regressor import tracked_angular_da

    member_logits = [survival.predict_logits(m, lines) for m in members]
    logits = np.mean(member_logits, axis=0)
    hz, _ = split_logits(variant, logits)
    cal = lines.split == "cal"
    temps = None
    if hz is not None:
        ok = ~lines.early_lost[cal]
        temps = fit_temperatures(hz[cal][ok], lines.bin_index[cal][ok], np.ones(ok.sum(), bool))
    true = tracked_angular_da(lines)[:, -1]
    pair_true = fa.per_pair(lines, true)
    ens = readouts(variant, logits, lines, temps)
    each = [readouts(variant, lg, lines, temps) for lg in member_logits]
    rec = {"readouts": {}, "orbit": {}, "temperatures": None if temps is None else np.asarray(temps).tolist()}
    if hz is not None:
        s = survival.survival_from_logits(__import__("torch").as_tensor(hz / temps)).numpy()
        for g in ("val", "test", "ood"):
            mask = groups[g][:, None] & ~lines.early_lost
            rec["orbit"][g] = {"ibs": integrated_brier(s[mask], lines.surv[mask], spec["horizons"]),
                               "concordance": td_concordance(s[mask], lines.time[mask], lines.event[mask],
                                                             np.asarray(spec["edges"]))}
    for ro, (da, lo, hi) in ens.items():
        pair = fa.per_pair(lines, da)
        q_line = conformal_quantile(np.abs(da[cal] - true[cal]), 0.1)
        cal_ids = np.unique(lines.pair_id[cal])
        q_pair = conformal_quantile(np.abs(pair[cal_ids] - pair_true[cal_ids]), 0.1)
        r = {"line": {}, "pair": {}, "scan": {}, "q_line": float(q_line), "q_pair": float(q_pair)}
        for g, mask in groups.items():
            r["line"][g] = level_metrics(true[mask], da[mask], threshold, q_line,
                                         None if lo is None else lo[mask], None if hi is None else hi[mask])
            ids = np.unique(lines.pair_id[mask])
            pm = level_metrics(pair_true[ids], pair[ids], threshold, q_pair)
            single = [fa.metrics(pair_true[ids], fa.per_pair(lines, e[ro][0])[ids], threshold)["mae"] for e in each]
            pm["member_mae_mean"], pm["member_mae_std"] = float(np.mean(single)), float(np.std(single, ddof=1))
            r["pair"][g] = pm
        if scan is not None:
            sl, sgroups = scan
            slog = np.mean([survival.predict_logits(m, sl) for m in members], axis=0)
            sda, slo, shi = readouts(variant, slog, sl, temps)[ro]
            strue = tracked_angular_da(sl)[:, -1]
            spair, spair_true = fa.per_pair(sl, sda), fa.per_pair(sl, strue)
            for g, mask in sgroups.items():
                ids = np.unique(sl.pair_id[mask])
                r["scan"][g] = level_metrics(spair_true[ids], spair[ids], threshold, q_pair)
                r["scan"][g]["line_mae"] = float(np.mean(np.abs(sda[mask] - strue[mask])))
                r["scan"][g]["line_coverage"] = float(np.mean(np.abs(sda[mask] - strue[mask]) <= q_line))
        rec["readouts"][ro] = r
    return rec


# ---------------------------------------------------------------- run
def run(args) -> int:
    import torch

    import learning_curve as lc
    from henonda.models.survival import device_for

    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg, sub, threshold, lines, groups, scan = lc.load_everything(args)
    device = device_for(cfg.context)
    torch.set_num_threads(max(1, args.threads))
    names = args.only or list(VARIANTS)
    for name in names:
        folder = out / name
        model_dir = folder / "models" / "survnet"
        model_dir.mkdir(parents=True, exist_ok=True)
        if (folder / "metrics.json").exists():
            say(f"{name}: done")
            continue
        if args.models_from and not any(model_dir.glob("member*.pt")):
            src = Path(args.models_from).expanduser() / name / "models" / "survnet"
            for f in src.glob("member*.pt"):
                shutil.copy2(f, model_dir / f.name)
        say(f"=== {name}")
        t0 = time.time()
        members = ensemble(name, lines, cfg, model_dir, device, epochs=args.epochs)
        rec = {"variant": name, "features": Path(args.features).name, "clip": bool(args.clip),
               "threshold": threshold, "train_seconds": round(time.time() - t0, 1)}
        rec.update(evaluate(name, members, lines, groups, scan, threshold, sub))
        (folder / "metrics.json").write_text(json.dumps(rec, indent=1) + "\n")
        for ro, r in rec["readouts"].items():
            t = r["pair"]["test"]
            msg = (f"{name:8s} {ro:12s} pair MAE val {r['pair']['val']['mae']:.4f} test {t['mae']:.4f} "
                   f"(cov {t['coverage']:.2f}, margin acc. bad {t['margin_accepted_bad']}) ood "
                   f"{r['pair']['ood']['mae']:.4f}")
            if r["scan"]:
                msg += f" scan {r['scan']['all']['mae']:.4f} (cov {r['scan']['all']['coverage']:.2f})"
            say(msg)
        if rec["orbit"]:
            say(f"{name:8s} orbit level test: IBS {rec['orbit']['test']['ibs']:.4f} "
                f"concordance {rec['orbit']['test']['concordance']:.3f}")
        del members
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return summary(args)


def summary(args) -> int:
    out = Path(args.out).expanduser().resolve()
    recs = [json.loads(f.read_text()) for f in sorted(out.glob("*/metrics.json"))]
    if not recs:
        raise SystemExit("no finished variant")
    rows = []
    for rec in recs:
        for ro, r in rec["readouts"].items():
            rows.append((rec, ro, r))
    rows.sort(key=lambda x: x[2]["pair"]["val"]["mae"])
    has_scan = bool(rows[0][2]["scan"])
    head = ["variant", "read-out", "val", "test", "± members", "ood", "line MAE test", "cov. line test",
            "cov. pair test", "cov. pair ood", "own 5-95 % cov. test", "Spearman test",
            "acc. bad test (margin)", "IBS test", "C test"]
    if has_scan:
        head += ["scan", "cov. pair scan", "acc. bad scan (margin)"]
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    for rec, ro, r in rows:
        p, ln = r["pair"], r["line"]
        own = ln["test"].get("own_interval_coverage")
        orb = rec["orbit"].get("test")
        cells = [rec["variant"], ro, f"{p['val']['mae']:.4f}", f"{p['test']['mae']:.4f}",
                 f"{p['test']['member_mae_std']:.4f}", f"{p['ood']['mae']:.4f}", f"{ln['test']['mae']:.4f}",
                 f"{ln['test']['coverage']:.2f}", f"{p['test']['coverage']:.2f}", f"{p['ood']['coverage']:.2f}",
                 "–" if own is None else f"{own:.2f}", f"{p['test']['spearman']:.3f}",
                 f"{p['test']['accepted_bad']}/{p['test']['n_below']} ({p['test']['margin_accepted_bad']})",
                 "–" if orb is None else f"{orb['ibs']:.4f}", "–" if orb is None else f"{orb['concordance']:.3f}"]
        if has_scan:
            s = r["scan"]["all"]
            cells += [f"{s['mae']:.4f}", f"{s['coverage']:.2f}",
                      f"{s['accepted_bad']}/{s['n_below']} ({s['margin_accepted_bad']})"]
        lines.append("| " + " | ".join(cells) + " |")
    text = ("# Edge-position head against the survival read-out\n\n"
            f"Features `{recs[0]['features']}`, inputs clipped: {recs[0]['clip']}; 5-member ensembles; "
            "pair DA = mean of the angular DA over the 22 angles at 10^6 turns; conformal intervals "
            "(90 %) calibrated on the calibration split, at the line and at the pair level; 'margin' = "
            "accepted although below the threshold when the lower conformal bound is required to exceed "
            "it; IBS and C from the hazard head where there is one (temperature-scaled). Sorted by "
            "validation error.\n\n" + "\n".join(lines) + "\n")
    (out / "summary.md").write_text(text)
    print(text)
    if getattr(args, "markdown", None):
        Path(args.markdown).expanduser().write_text(text)
    if getattr(args, "figure", None):
        figure(rows, has_scan, Path(args.figure).expanduser())
    return 0


def figure(rows, has_scan, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    labels = [f"{rec['variant']}\n{ro.replace('edge-', 'edge ')}" for rec, ro, _ in rows]
    groups = ["val", "test", "ood"] + (["scan"] if has_scan else [])
    colors = {"val": "#999999", "test": "#b2182b", "ood": "#ef8a62", "scan": "#67001f"}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.6), gridspec_kw={"width_ratios": [1.4, 1]})
    x = np.arange(len(rows))
    w = 0.8 / len(groups)
    ax = axes[0]
    for i, g in enumerate(groups):
        vals = [(r["scan"]["all"]["mae"] if g == "scan" else r["pair"][g]["mae"]) for _, _, r in rows]
        errs = [(0 if g != "test" else r["pair"]["test"]["member_mae_std"]) for _, _, r in rows]
        ax.bar(x + (i - (len(groups) - 1) / 2) * w, vals, w, yerr=errs, color=colors[g], label=g, capsize=2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("pair DA error at $10^6$ turns")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    ax = axes[1]
    for i, g in enumerate(["test", "ood"] + (["scan"] if has_scan else [])):
        vals = [(r["scan"]["all"]["coverage"] if g == "scan" else r["pair"][g]["coverage"]) for _, _, r in rows]
        ax.bar(x + (i - 1) * w, vals, w, color=colors[g], label=g)
    ax.axhline(0.9, color="k", lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("coverage, 90 % conformal interval (pair)", fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)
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
            p.add_argument("--only", nargs="+", choices=list(VARIANTS))
            p.add_argument("--models-from")
            p.add_argument("--epochs", type=int, default=0, help="override (quick tests)")
            p.add_argument("--context", default="cupy", choices=["cpu", "cupy"])
            p.add_argument("--threads", type=int, default=4)
    args = ap.parse_args(argv)
    return {"run": run, "summary": summary}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
