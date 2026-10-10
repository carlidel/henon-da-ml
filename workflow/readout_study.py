#!/usr/bin/env python
"""How should the DA be read from the network, and trained for?

The study turns the per-orbit survival probabilities S_j of a radial line into
a DA as sum_j (r_j - r_{j-1}) prod_{i<=j} S_i: the expected connected radius if
the orbits survived independently of each other. They do not (inner orbits
survive when outer ones do), and the product of some thirty probabilities
slightly below one pulls the DA down. The same product is in the DA term of the
training loss. This script retrains the same network (same data, splits,
features, architecture, seeds, ensemble size) with other formulations and reads
each of them out in several ways.

Training variants
    product   hazard NLL + lambda * DA error, DA from the product (the study's loss)
    nll       hazard NLL only
    runmin    hazard NLL + lambda * DA error, DA from the running minimum of S
    da-only   DA error only (running minimum): the DA is regressed, survival is internal
    edge      no per-orbit survival: for every horizon a categorical distribution of the
              position of the edge along the line (cross-entropy + lambda * DA error)

Read-outs of the DA at the label horizon
    product, runmin, thr0.5   for the variants with per-orbit survival
    expect, median, mode      for the edge variant

    python workflow/readout_study.py run --model <results/preset of the training> \
        --features <folder of one subset of workflow/feature_ablation.py> --out <folder> \
        [--scan <tune scan root>] [--only VARIANT ...]
    python workflow/readout_study.py summary --out <folder>

The combination is chosen on the validation split only (lowest error of the pair
DA); calibration, test, out-of-distribution pairs and the tune scan are reported.
Every member of an ensemble is also evaluated alone, to show the scatter between
trainings.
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

VARIANTS = ("product", "nll", "runmin", "da-only", "edge")
READOUTS = {"edge": ("expect", "median", "mode")}
SURVIVAL_READOUTS = ("product", "runmin", "thr0.5")
CALIBRATED = ("product", "nll", "runmin")  # trained with the hazard NLL: temperature scaling applies


def say(msg: str) -> None:
    print(f"[readout {time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- losses
def variant_loss(variant: str, model, batch, lam: float):
    import torch
    import torch.nn.functional as F

    from henonda.models.survival import connected_da_torch, survival_from_logits, survival_nll

    logits = model(batch["x_orbit"], batch["x_map"], batch["valid"])
    valid, r = batch["valid"], batch["r"]
    vf = valid.to(logits.dtype)
    scale = r[:, -1:].clamp(min=1e-12)
    s_true = batch["surv"] * vf[..., None]
    da_true = connected_da_torch(r, s_true)
    if variant == "edge":
        scores = edge_scores(logits, vf)
        n_true = torch.cumprod(s_true, dim=1).sum(dim=1).round().long()  # connected orbits, (B, K)
        ce = F.cross_entropy(scores, n_true)
        da_pred = (torch.softmax(scores, dim=1)[:, 1:] * r[..., None]).sum(dim=1)
        return ce + lam * ((da_pred - da_true) / scale).pow(2).mean()
    s_pred = survival_from_logits(logits) * vf[..., None]
    if variant in ("runmin", "da-only"):
        dr = torch.diff(r, dim=1, prepend=torch.zeros_like(r[:, :1]))
        da_pred = (dr[..., None] * torch.cummin(s_pred, dim=1).values).sum(dim=1)
    else:
        da_pred = connected_da_torch(r, s_pred)
    ld = ((da_pred - da_true) / scale).pow(2).mean()
    if variant == "da-only":
        return ld
    ls = survival_nll(logits, batch["bin"], valid)
    return ls if variant == "nll" else ls + lam * ld


def edge_scores(logits, vf):
    """Scores (B, R + 1, K) of 'exactly j orbits of the connected region survive', j = 0..R.
    The edge cannot lie beyond an orbit already lost at the feature horizon."""
    import torch

    allowed = torch.cumprod(vf, dim=1)[..., None] > 0
    z = logits.masked_fill(~allowed, -1e9)
    return torch.cat([torch.zeros_like(z[:, :1]), z], dim=1)


def train_member(variant: str, train, val, tc, device, label: str):
    """The training loop of henonda.models.survival.train_member with another loss."""
    import torch

    from henonda.models.survival import SurvivalNet, tensors

    torch.manual_seed(tc.seed)
    gen = np.random.default_rng(tc.seed)
    tr, va = tensors(train, device), tensors(val, device)
    n, n_r, f = tr["x_orbit"].shape
    model = SurvivalNet(f, tr["x_map"].shape[1], n_r, tr["surv"].shape[-1], tc.d_model, tc.heads,
                        tc.layers, tc.dropout).to(device)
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
            loss = variant_loss(variant, model, {k: v[idx] for k, v in tr.items()}, tc.lambda_da)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            tl = variant_loss(variant, model, tr, tc.lambda_da).item()
            vl = variant_loss(variant, model, va, tc.lambda_da).item()
        history.append({"epoch": epoch, "train": tl, "val": vl})
        if vl < best:
            best, best_state = vl, {k: v.detach().clone() for k, v in model.state_dict().items()}
        if (epoch + 1) % 10 == 0:
            say(f"{label}: epoch {epoch + 1}/{tc.epochs} train {tl:.5f} val {vl:.5f} (best {best:.5f}), "
                f"{(time.time() - t0) / (epoch + 1):.1f} s/epoch")
    model.load_state_dict(best_state)
    model.eval()
    return model, history


def ensemble(variant: str, lines, cfg, model_dir: Path, device: str):
    import torch

    from henonda.models.survival import SurvivalNet, TrainConfig, tensors

    train, val = lines.subset(lines.split == "train"), lines.subset(lines.split == "val")
    members = []
    for m in range(cfg.train.net_ensemble):
        tc = TrainConfig.from_study(cfg, seed=cfg.train.seed + m)
        done = model_dir / f"member{m}.pt"
        if done.exists():
            saved = torch.load(done, map_location=device, weights_only=False)
            t = tensors(train.subset(slice(0, 1)))
            model = SurvivalNet(t["x_orbit"].shape[-1], t["x_map"].shape[-1], t["x_orbit"].shape[1],
                                t["surv"].shape[-1], tc.d_model, tc.heads, tc.layers, tc.dropout).to(device)
            model.load_state_dict(saved["state"])
            model.eval()
            say(f"{variant} member {m + 1}: loaded {done.name}")
        else:
            model, hist = train_member(variant, train, val, tc, device, f"{variant} member {m + 1}")
            torch.save({"state": model.state_dict(), "history": hist, "variant": variant}, done)
        members.append(model)
    return members


# ---------------------------------------------------------------- read-outs
def readouts(variant: str, logits: np.ndarray, lines, temps=None) -> dict:
    """Angular DA (L,) at the label horizon for every read-out of a variant."""
    from henonda.aggregate import connected_da, survival_from_logits

    r = lines.r
    if variant == "edge":
        z = logits[..., -1].astype(float)
        allowed = np.cumprod(~lines.early_lost, axis=1) > 0
        z = np.where(allowed, z, -np.inf)
        sc = np.concatenate([np.zeros_like(z[:, :1]), z], axis=1)
        sc -= sc.max(axis=1, keepdims=True)
        p = np.exp(sc)
        p /= p.sum(axis=1, keepdims=True)
        rr = np.concatenate([np.zeros_like(r[:, :1]), r], axis=1)
        rows = np.arange(len(r))
        return {"expect": (p * rr).sum(axis=1),
                "median": rr[rows, (np.cumsum(p, axis=1) >= 0.5).argmax(axis=1)],
                "mode": rr[rows, p.argmax(axis=1)]}
    lg = logits / temps if temps is not None else logits
    s = np.where(lines.early_lost, 0.0, survival_from_logits(lg)[..., -1])
    dr = np.diff(r, axis=-1, prepend=0.0)
    return {"product": connected_da(r, s),
            "runmin": np.sum(dr * np.minimum.accumulate(s, axis=-1), axis=-1),
            "thr0.5": connected_da(r, (s > 0.5).astype(float))}


def evaluate(variant, members, lines, groups: dict, threshold: float, temps_from=None) -> tuple:
    """Metrics of the ensemble and of every member alone; returns (record, temps, ensemble DA)."""
    import feature_ablation as fa
    from henonda.aggregate import fit_temperatures
    from henonda.models import survival
    from henonda.models.knob_regressor import tracked_angular_da

    member_logits = [survival.predict_logits(m, lines) for m in members]
    logits = np.mean(member_logits, axis=0)
    temps = temps_from
    if variant in CALIBRATED and temps is None:
        cal = lines.split == "cal"
        ok = ~lines.early_lost[cal]
        temps = fit_temperatures(logits[cal][ok], lines.bin_index[cal][ok], np.ones(ok.sum(), bool))
    true = tracked_angular_da(lines)[:, -1]
    pair_true = fa.per_pair(lines, true)
    ens = readouts(variant, logits, lines, temps)
    each = [readouts(variant, lg, lines, temps) for lg in member_logits]
    rec = {}
    for ro, da in ens.items():
        pair = fa.per_pair(lines, da)
        rec[ro] = {}
        for g, mask in groups.items():
            ids = np.unique(lines.pair_id[mask])
            met = fa.metrics(pair_true[ids], pair[ids], threshold)
            single = [fa.metrics(pair_true[ids], fa.per_pair(lines, e[ro])[ids], threshold) for e in each]
            met["member_mae_mean"] = float(np.mean([s["mae"] for s in single]))
            met["member_mae_std"] = float(np.std([s["mae"] for s in single], ddof=1))
            met["member_bias_mean"] = float(np.mean([s["bias"] for s in single]))
            rec[ro][g] = met
    return rec, temps, ens


# ---------------------------------------------------------------- run
def run(args) -> int:
    import pandas as pd
    import torch

    import feature_ablation as fa
    from henonda.config import load_config
    from henonda.dataset import build_lines
    from henonda.models.survival import device_for

    model = Path(args.model).expanduser().resolve()
    feat = Path(args.features).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(REPO / "configs" / f"{args.preset}.yaml", overrides={"context": args.context})
    device = device_for(cfg.context)
    full_spec = json.loads((model / "dataset" / "transforms.json").read_text())
    full_spec.pop("_provenance", None)
    sub = json.loads((feat / "dataset" / "transforms.json").read_text())
    e6 = model / "report" / "E6.json"
    threshold = float(json.loads(e6.read_text())["records"][0]["threshold"]) if e6.exists() else 0.154
    names = args.only or list(VARIANTS)
    todo = [n for n in names if not (out / n / "metrics.json").exists()]
    say(f"features of {feat.name} ({len(sub['orbit']['columns'])} orbit features); "
        f"{len(todo)} variants to do: {', '.join(todo) or 'none'}")
    if not todo:
        return summary(args)
    torch.set_num_threads(max(1, args.threads))
    lines = build_lines(fa.study_frame(model), sub)
    clip = None
    if args.clip:  # no input beyond the range it has in the training split
        tr = lines.split == "train"
        clip = (lines.x_orbit[tr].reshape(-1, lines.x_orbit.shape[-1]).min(0),
                lines.x_orbit[tr].reshape(-1, lines.x_orbit.shape[-1]).max(0),
                lines.x_map[tr].min(0), lines.x_map[tr].max(0))
        n_out = float(((lines.x_map < clip[2] - 1e-6) | (lines.x_map > clip[3] + 1e-6)).any(1)[~tr].mean())
        lines.x_orbit = np.clip(lines.x_orbit, clip[0], clip[1])
        lines.x_map = np.clip(lines.x_map, clip[2], clip[3])
        say(f"inputs clipped to the training range ({n_out:.1%} of the held-out study lines had a "
            f"map feature outside it)")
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
        scan = (sl, sgroups, spairs)
        del sframe

    for name in todo:
        folder = out / name
        model_dir = folder / "models" / "survnet"
        model_dir.mkdir(parents=True, exist_ok=True)
        if args.models_from and not any(model_dir.glob("member*.pt")):  # same networks, other inputs
            for f in (Path(args.models_from).expanduser() / name / "models" / "survnet").glob("member*.pt"):
                shutil.copy2(f, model_dir / f.name)
        if name == "product" and not any(model_dir.glob("member*.pt")):
            for f in (feat / "models" / "survnet").glob("member*.pt"):  # the study's loss, already trained
                shutil.copy2(f, model_dir / f.name)
        say(f"=== {name}")
        t0 = time.time()
        members = ensemble(name, lines, cfg, model_dir, device)
        rec = {"variant": name, "features": feat.name, "threshold": threshold, "clip": bool(args.clip),
               "train_seconds": round(time.time() - t0, 1), "study": {}, "scan": {}}
        rec["study"], temps, _ = evaluate(name, members, lines, groups, threshold)
        rec["temperatures"] = None if temps is None else np.asarray(temps).tolist()
        if scan is not None:
            sl, sgroups, spairs = scan
            rec["scan"], _, ens = evaluate(name, members, sl, sgroups, threshold, temps_from=temps)
            tab = spairs.copy()
            for ro, da in ens.items():
                tab = tab.merge(fa.per_pair(sl, da).rename(f"da_{ro}").reset_index(), on="pair_id")
            tab.to_parquet(folder / "pred_scan.parquet", index=False)
        (folder / "metrics.json").write_text(json.dumps(rec, indent=1) + "\n")
        for ro, g in rec["study"].items():
            line = (f"{name:8s} {ro:8s} val {g['val']['mae']:.4f} ({g['val']['bias']:+.4f})  "
                    f"test {g['test']['mae']:.4f} +- {g['test']['member_mae_std']:.4f} between members")
            if rec["scan"]:
                s = rec["scan"][ro]["all"]
                line += f"  scan {s['mae']:.4f} ({s['bias']:+.4f})"
            say(line)
        del members
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    say("all variants done")
    return summary(args)


def summary(args) -> int:
    out = Path(args.out).expanduser().resolve()
    recs = [json.loads(f.read_text()) for f in sorted(out.glob("*/metrics.json"))]
    if not recs:
        raise SystemExit("no finished variant")
    rows = [{"variant": r["variant"], "readout": ro, "study": g, "scan": r["scan"].get(ro, {})}
            for r in recs for ro, g in r["study"].items()]
    rows.sort(key=lambda x: x["study"]["val"]["mae"])
    chosen = rows[0]
    result = {"rule": "lowest validation error of the pair DA", "features": recs[0]["features"],
              "chosen": {"variant": chosen["variant"], "readout": chosen["readout"]}, "rows": rows}
    if getattr(args, "adopt", None):  # what the study uses, when it is not what the rule gives
        variant, readout = args.adopt.split("/")
        result["adopted"] = {"variant": variant, "readout": readout, "why": args.why or ""}
    (out / "readout.json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"{'variant':9s} {'read-out':8s} {'val':>7s} {'cal':>7s} {'test':>7s} {'+-memb':>7s} {'bias':>8s} "
          f"{'ood':>7s} {'scan':>7s} {'bias':>8s}  scan per amplitude")
    for x in rows:
        s, sc = x["study"], x["scan"]
        per = " ".join(f"{sc[k]['mae']:.3f}" for k in sc if k != "all")
        print(f"{x['variant']:9s} {x['readout']:8s} {s['val']['mae']:7.4f} {s['cal']['mae']:7.4f} "
              f"{s['test']['mae']:7.4f} {s['test']['member_mae_std']:7.4f} {s['test']['bias']:+8.4f} "
              f"{s['ood']['mae']:7.4f} " + (f"{sc['all']['mae']:7.4f} {sc['all']['bias']:+8.4f}  {per}"
                                            if sc else ""))
    print(f"rule: {result['rule']}; chosen: {chosen['variant']} / {chosen['readout']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("run", "summary"):
        p = sub.add_parser(name)
        p.add_argument("--preset", default="reduced")
        p.add_argument("--out", required=True, help="folder of this study (outside the study results)")
        p.add_argument("--adopt", help="VARIANT/READOUT used by the study, recorded next to the rule's choice")
        p.add_argument("--why", help="reason when --adopt differs from the rule")
        if name == "run":
            p.add_argument("--model", required=True, help="results directory of the training run")
            p.add_argument("--features", required=True,
                           help="subset folder of workflow/feature_ablation.py (its features are used)")
            p.add_argument("--scan", help="root of a tune scan to evaluate on (inspection only)")
            p.add_argument("--only", nargs="+", choices=list(VARIANTS))
            p.add_argument("--clip", action="store_true",
                           help="clip every input to the range it has in the training split")
            p.add_argument("--models-from", help="folder of a previous run whose trained networks are reused")
            p.add_argument("--context", default="cupy", choices=["cpu", "cupy"])
            p.add_argument("--threads", type=int, default=4)
    args = ap.parse_args(argv)
    return {"run": run, "summary": summary}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
