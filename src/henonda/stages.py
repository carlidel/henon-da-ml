"""One function per pipeline stage: read inputs, compute, write a stamped artifact.

These are what the Snakemake rules call (through ``henonda stage <name>``);
each is a pure function of the config and its input files, so any pair can
be regenerated alone.
"""

from __future__ import annotations

import functools
import logging
from pathlib import Path

import numpy as np

from henonda import io
from henonda.config import StudyConfig, config_hash

log = logging.getLogger(__name__)


@functools.lru_cache(maxsize=4)
def _spectrum(cfg_json: str):
    from henonda.config import StudyConfig
    from henonda.lattice import spectrum_from_config

    return spectrum_from_config(StudyConfig.model_validate_json(cfg_json))


def spectrum(cfg: StudyConfig):
    return _spectrum(cfg.model_dump_json())


def context(cfg: StudyConfig):
    from henonda.lattice import make_context

    return make_context(cfg.context, cfg.compute.omp_threads)


def pair_row(pairs_path, pair_id: str) -> dict:
    df = io.read_table(pairs_path)
    rows = df[df.pair_id == pair_id]
    if len(rows) != 1:
        raise KeyError(f"pair {pair_id} not in {pairs_path}")
    return rows.iloc[0].to_dict()


def _line(cfg, row, ctx):
    from henonda.lattice import build_line, element_specs

    return build_line(element_specs(cfg, row), spectrum(cfg), context=ctx,
                      loss_radius=cfg.grid.loss_radius)


def _ckpt(cfg, stage, pair_id) -> tuple[Path, str]:
    return cfg.results_dir / "ckpt" / stage / pair_id, f"{config_hash(cfg)}:{stage}:{pair_id}"


# ---------------------------------------------------------------- stages
def design(cfg: StudyConfig, out) -> None:
    from henonda.design import build_pairs

    io.write_table(build_pairs(cfg), out, cfg, kind="pairs")


def modulation(cfg: StudyConfig, out) -> None:
    sp = spectrum(cfg)
    spec = cfg.modulation_spec()
    rep = sp.log_rounding()
    io.write_json(out, {**rep, "eps_k": list(spec["eps_k"]), "reference": spec["reference"]},
                  cfg, kind="modulation")


def map_features(cfg: StudyConfig, pairs_path, out) -> None:
    from henonda.mapfeat import map_features_for_pairs

    pairs = io.read_table(pairs_path)
    io.write_table(map_features_for_pairs(cfg, pairs), out, cfg, kind="map_features")


def coarse(cfg: StudyConfig, pairs_path, pair_id: str, out) -> None:
    from henonda.grid import coarse_scan

    ctx = context(cfg)
    res = coarse_scan(cfg, _line(cfg, pair_row(pairs_path, pair_id), ctx), context=ctx)
    io.write_npz(out, res, cfg, kind="coarse")


def _grid(cfg, coarse_path):
    from henonda.grid import band_grid

    return band_grid(cfg, io.read_npz(coarse_path)["r_edge"])


def orbits(cfg: StudyConfig, pairs_path, pair_id: str, coarse_path, out) -> None:
    from henonda.indicators import run_stage
    from henonda.lattice import element_specs

    ctx = context(cfg)
    row = pair_row(pairs_path, pair_id)
    table = run_stage(cfg, pair_id, element_specs(cfg, row), spectrum(cfg),
                      _grid(cfg, coarse_path), context=ctx)
    io.write_table(table, out, cfg, kind="orbits")


def labels(cfg: StudyConfig, pairs_path, pair_id: str, coarse_path, out) -> None:
    from henonda.track import run_labels

    ctx = context(cfg)
    ck, key = _ckpt(cfg, "labels", pair_id)
    res = run_labels(cfg, _line(cfg, pair_row(pairs_path, pair_id), ctx),
                     _grid(cfg, coarse_path), ckpt_dir=ck, run_key=key, context=ctx)
    io.write_npz(out, res, cfg, kind="labels")


def replicas(cfg: StudyConfig, pairs_path, pair_id: str, coarse_path, labels_path, out) -> None:
    from henonda.track import grid_from_labels, run_replicas

    ctx = context(cfg)
    lab = io.read_npz(labels_path)
    ck, key = _ckpt(cfg, "replicas", pair_id)
    res = run_replicas(cfg, _line(cfg, pair_row(pairs_path, pair_id), ctx), grid_from_labels(lab),
                       lab, io.read_npz(coarse_path)["r_edge"], ckpt_dir=ck, run_key=key,
                       context=ctx)
    io.write_npz(out, res, cfg, kind="replicas")


def continuation(cfg: StudyConfig, stage: str, pairs_path, pair_id: str, labels_path, prev_path,
                 out) -> None:
    """``stage`` = long (from labels) or gold (from long)."""
    from henonda.track import grid_from_labels, run_continuation

    ctx = context(cfg)
    lab = io.read_npz(labels_path)
    prev = io.read_npz(prev_path)
    target, chunk = ((cfg.long.turns, cfg.long.chunk_turns) if stage == "long"
                     else (cfg.gold.turns, cfg.gold.chunk_turns))
    ck, key = _ckpt(cfg, stage, pair_id)
    res = run_continuation(cfg, _line(cfg, pair_row(pairs_path, pair_id), ctx),
                           grid_from_labels(lab), prev, target, chunk, ckpt_dir=ck, run_key=key,
                           context=ctx)
    io.write_npz(out, res, cfg, kind=stage)


def results_path(cfg: StudyConfig, kind: str, pair_id: str | None = None) -> Path:
    tmpl = io.SCHEMAS[kind].path
    return cfg.results_dir / (tmpl.format(pair=pair_id) if pair_id else tmpl)


def run_pair(cfg: StudyConfig, pair_id: str, with_replicas=True) -> dict:
    """Run every per-pair stage for one pair (used by tests and debugging)."""
    paths = {k: results_path(cfg, k, pair_id) for k in ("coarse", "orbits", "labels", "replicas",
                                                        "long", "gold")}
    pairs = results_path(cfg, "pairs")
    if not pairs.exists():
        design(cfg, pairs)
    row = pair_row(pairs, pair_id)
    coarse(cfg, pairs, pair_id, paths["coarse"])
    orbits(cfg, pairs, pair_id, paths["coarse"], paths["orbits"])
    labels(cfg, pairs, pair_id, paths["coarse"], paths["labels"])
    if with_replicas:
        replicas(cfg, pairs, pair_id, paths["coarse"], paths["labels"], paths["replicas"])
    if row["long"]:
        continuation(cfg, "long", pairs, pair_id, paths["labels"], paths["labels"], paths["long"])
    if row["gold"]:
        continuation(cfg, "gold", pairs, pair_id, paths["labels"], paths["long"], paths["gold"])
    return {k: v for k, v in paths.items() if v.exists()}


def dataset(cfg: StudyConfig, pairs_path, map_features_path, out_targets, out_transforms) -> None:
    """Assemble the survival dataset (targets table + train-only transforms)."""
    from henonda.dataset import assemble

    root = cfg.results_dir
    pairs = io.read_table(pairs_path)
    targets, spec = assemble(
        cfg, pairs, io.read_table(map_features_path),
        lambda p: io.read_table(root / "orbits" / f"{p}.parquet"),
        lambda p: io.read_npz(root / "labels" / f"{p}.npz"),
    )
    io.write_table(targets, out_targets, cfg, kind="targets")
    io.write_json(out_transforms, spec, cfg, kind="transforms")


# ---------------------------------------------------------------- training
MODELS = ("fli_threshold", "lightgbm", "knob", "knob_seed", "survnet")


def _lines(cfg, targets_path, transforms_path):
    from henonda.dataset import load_lines

    targets = io.read_table(targets_path)
    spec = io.read_json(transforms_path)
    spec.pop("_provenance", None)
    return load_lines(cfg.results_dir, targets, spec), spec


def _orbit_predictions(lines, s, logits=None):
    import pandas as pd

    n_l, n_r, k = s.shape
    df = pd.DataFrame({
        "pair_id": np.repeat(lines.pair_id, n_r),
        "angle_index": np.repeat(lines.angle_index, n_r).astype(np.int64),
        "radius_index": np.tile(np.arange(n_r), n_l).astype(np.int64),
    })
    for j in range(k):
        df[f"s_{j}"] = s[..., j].ravel().astype(float)
    if logits is not None:
        for j in range(k):
            df[f"logit_{j}"] = logits[..., j].ravel().astype(float)
    return df


def train(cfg: StudyConfig, model: str, targets_path, transforms_path, out) -> None:
    """Fit one model on the training split and predict every line of every split."""
    import json
    import os

    import pandas as pd
    import torch

    from henonda.models import baselines, knob_regressor, survival

    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "1"))))
    lines, spec = _lines(cfg, targets_path, transforms_path)
    train_l = lines.subset(lines.split == "train")
    val_l = lines.subset(lines.split == "val")
    model_dir = cfg.results_dir / "models" / model
    model_dir.mkdir(parents=True, exist_ok=True)
    k = len(spec["horizons"])
    if model == "fli_threshold":
        # the FLI is read from the orbit tables, so that this baseline does not depend on
        # which orbit features the other models are given (dataset.orbit_features)
        from henonda.dataset import load_frame

        last = len(cfg.tracking.sample_turns) - 1
        frame = load_frame(cfg.results_dir, io.read_table(targets_path)).sort_values(
            ["pair_id", "angle_index", "radius_index"], kind="stable")
        fli = np.maximum(frame[f"fli_birkhoff_s{last}"].to_numpy(float), 1e-8)  # NaN: invalid
        fli = fli.reshape(lines.r.shape)
        tr = lines.split == "train"
        ok = ~train_l.early_lost
        cuts = baselines.fit_fli_threshold(fli[tr][ok], train_l.surv[ok])
        s = baselines.predict_fli_threshold(fli.ravel(), cuts).reshape(lines.surv.shape)
        (model_dir / "cuts.json").write_text(json.dumps(cuts.tolist()))
        df = _orbit_predictions(lines, s)
    elif model == "lightgbm":
        xt = baselines.flat_features(train_l)
        ok = ~train_l.early_lost.ravel()
        xv = baselines.flat_features(val_l)
        okv = ~val_l.early_lost.ravel()
        models = baselines.fit_lightgbm(
            xt[ok], train_l.surv.reshape(-1, k)[ok], xv[okv], val_l.surv.reshape(-1, k)[okv],
            rounds=cfg.train.lgbm_rounds, early_stopping=cfg.train.lgbm_early_stopping,
            num_leaves=cfg.train.lgbm_num_leaves, seed=cfg.train.seed)
        for i, m in enumerate(models):
            if not isinstance(m, float):
                m.save_model(str(model_dir / f"horizon{i}.txt"))
        s = baselines.predict_lightgbm(models, baselines.flat_features(lines))
        df = _orbit_predictions(lines, s.reshape(lines.surv.shape))
    elif model in ("knob", "knob_seed"):
        pairs = io.read_table(cfg.results_dir / "pairs.parquet")
        with_seed = model == "knob_seed"
        alpha = (lines.angle_index + 0.5) * (np.pi / 2) / cfg.grid.n_angles

        def xk(ls, a):
            return knob_regressor.knob_matrix(pairs, ls.pair_id, a, with_seed)

        tr_mask, va_mask = lines.split == "train", lines.split == "val"
        y = knob_regressor.tracked_angular_da(lines)
        reg = knob_regressor.KnobRegressor(hidden=cfg.train.knob_hidden,
                                           epochs=cfg.train.knob_epochs, seed=cfg.train.seed)
        reg.fit(xk(train_l, alpha[tr_mask]), y[tr_mask], xk(val_l, alpha[va_mask]), y[va_mask])
        pred = reg.predict(xk(lines, alpha))
        df = pd.DataFrame({"pair_id": lines.pair_id,
                           "angle_index": lines.angle_index.astype(np.int64)})
        for i in range(k):
            df[f"da_{i}"] = pred[:, i].astype(float)
        torch.save(reg.net.state_dict(), model_dir / "weights.pt")
        io.write_table(df, out, cfg, kind="da_predictions")
        return
    elif model == "survnet":
        members, hist = survival.train_ensemble(train_l, val_l, cfg, log=log.info,
                                                model_dir=model_dir)
        io.write_json(model_dir / "history.json", {"members": hist})
        logits = survival.ensemble_logits(members, lines)
        s = survival.survival_from_logits(torch.as_tensor(logits)).numpy()
        df = _orbit_predictions(lines, s, logits)
    else:
        raise ValueError(f"unknown model {model}")
    io.write_table(df, out, cfg, kind="predictions")


# ---------------------------------------------------------------- aggregation
ORBIT_MODELS = ("fli_threshold", "lightgbm", "survnet")
KNOB_MODELS = ("knob", "knob_seed")


def _align(lines, df, cols):
    """Rows of a per-orbit prediction table as (L, R, len(cols)) in line order."""
    n_l, n_r = lines.r.shape
    key = {(p, a): i for i, (p, a) in enumerate(zip(lines.pair_id, lines.angle_index))}
    out = np.full((n_l, n_r, len(cols)), np.nan)
    li = np.array([key[(p, a)] for p, a in zip(df.pair_id, df.angle_index)])
    out[li, df.radius_index.to_numpy()] = df[cols].to_numpy()
    return out


def aggregate(cfg: StudyConfig, targets_path, transforms_path, pred_dir, out_angular, out_pair,
              out_calibration) -> None:
    """Temperature-scale the survival network on the calibration split, turn every
    model's predictions into connected angular and pair DA(t_k), and attach
    split-conformal intervals (angular and pair DA at the label horizon)."""
    import pandas as pd

    from henonda.aggregate import (
        angular_da,
        conformal_interval,
        conformal_quantile,
        fit_temperatures,
        survival_from_logits,
    )
    from henonda.models.knob_regressor import tracked_angular_da

    lines, spec = _lines(cfg, targets_path, transforms_path)
    k = len(spec["horizons"])
    s_cols = [f"s_{i}" for i in range(k)]
    how = cfg.evaluate.da_readout
    da = {"tracked": tracked_angular_da(lines)}
    for m in ("fli_threshold", "lightgbm"):
        pred = io.read_table(Path(pred_dir) / f"{m}.parquet")
        da[m] = angular_da(lines.r, _align(lines, pred, s_cols), lines.early_lost, how)
    sn = io.read_table(Path(pred_dir) / "survnet.parquet")
    logits = _align(lines, sn, [f"logit_{i}" for i in range(k)])
    cal = lines.split == "cal"
    valid = ~lines.early_lost[cal]
    temps = fit_temperatures(logits[cal][valid], lines.bin_index[cal][valid],
                             np.ones(valid.sum(), bool))
    da["survnet_raw"] = angular_da(lines.r, survival_from_logits(logits), lines.early_lost, how)
    da["survnet"] = angular_da(lines.r, survival_from_logits(logits / temps), lines.early_lost, how)
    for m in KNOB_MODELS:
        pred = io.read_table(Path(pred_dir) / f"{m}.parquet")
        key = {(p, a): i for i, (p, a) in enumerate(zip(pred.pair_id, pred.angle_index))}
        idx = [key[(p, a)] for p, a in zip(lines.pair_id, lines.angle_index)]
        da[m] = pred[[f"da_{i}" for i in range(k)]].to_numpy()[idx]

    base = pd.DataFrame({"pair_id": lines.pair_id, "angle_index": lines.angle_index,
                         "config_id": lines.config_id, "split": lines.split,
                         "ood_family": lines.ood_family, "seed_index": lines.seed_index})
    alpha = cfg.evaluate.conformal_alpha
    q_angle = conformal_quantile(da["survnet"][cal, -1] - da["tracked"][cal, -1], alpha)
    frames = []
    for m, arr in da.items():
        f = base.copy()
        f["model"] = m
        for i in range(k):
            f[f"da_{i}"] = arr[:, i]
        lo, hi = (conformal_interval(arr[:, -1], q_angle) if m == "survnet"
                  else (np.full(len(f), np.nan), np.full(len(f), np.nan)))
        f["lo_last"], f["hi_last"] = lo, hi
        frames.append(f)
    ang = pd.concat(frames, ignore_index=True)
    da_cols = [f"da_{i}" for i in range(k)]
    pair = (ang.groupby(["pair_id", "model", "config_id", "split", "ood_family", "seed_index"],
                        as_index=False)[da_cols].mean())
    sp, tr = pair[pair.model == "survnet"], pair[pair.model == "tracked"]
    merged = sp.merge(tr[["pair_id"] + da_cols], on="pair_id", suffixes=("", "_tr"))
    calp = merged.split == "cal"
    q_pair = conformal_quantile(merged.loc[calp, f"da_{k - 1}"] - merged.loc[calp, f"da_{k - 1}_tr"],
                                alpha)
    pair["lo_last"], pair["hi_last"] = np.nan, np.nan
    is_sn = pair.model == "survnet"
    lo, hi = conformal_interval(pair.loc[is_sn, f"da_{k - 1}"].to_numpy(), q_pair)
    pair.loc[is_sn, "lo_last"], pair.loc[is_sn, "hi_last"] = lo, hi
    io.write_table(ang, out_angular, cfg, kind="angular_da")
    io.write_table(pair, out_pair, cfg, kind="pair_da")
    io.write_json(out_calibration, {"temperatures": temps.tolist(), "q_angle": q_angle,
                                    "q_pair": q_pair, "alpha": alpha,
                                    "horizons": spec["horizons"],
                                    "n_cal_lines": int(cal.sum()), "n_cal_pairs": int(calp.sum())},
                  cfg, kind="calibration")


# ---------------------------------------------------------------- time head
def timehead_configs(pairs) -> list[str]:
    """Configurations fitted by the time head: those with test or OOD pairs."""
    sel = pairs[pairs.split.isin(["test", "ood"])]
    return sorted({c + (f"@{o}" if o else "") for c, o in zip(sel.config_id, sel.ood_family)})


def timehead(cfg: StudyConfig, pairs_path, pair_da_path, labels_dir, config_key: str, out) -> None:
    """Fit the time head for one configuration (``config_id[@ood_family]``) twice:
    on predicted DA at the horizons + tracked DA at the sample turns (model) and
    on tracked DA up to the label horizon (comparator)."""
    import pandas as pd

    from henonda.timehead import fit_configuration

    config_id, _, ood = config_key.partition("@")
    pairs = io.read_table(pairs_path)
    sel = pairs[(pairs.config_id == config_id) & (pairs.ood_family == ood)
                & pairs.split.isin(["test", "ood"])].sort_values("seed_index")
    pda = io.read_table(pair_da_path)
    spec_h = io.read_json(cfg.results_dir / "dataset" / "transforms.json")["horizons"]
    k = len(spec_h)
    th = cfg.timehead
    sample = np.asarray(cfg.tracking.sample_turns)
    series_model, series_comp = [], []
    for pid in sel.pair_id:
        lab = io.read_npz(Path(labels_dir) / f"{pid}.npz")
        turns, dap = lab["da_turns"], lab["da_pair"]
        at_sample = np.isin(turns, sample)
        pred = pda[(pda.pair_id == pid) & (pda.model == "survnet")][[f"da_{i}" for i in range(k)]]
        series_model.append((np.concatenate([turns[at_sample], spec_h]),
                             np.concatenate([dap[at_sample], pred.to_numpy()[0]])))
        series_comp.append((turns, dap))
    rows = []
    for da_model in th.models:
        for method, series in (("model", series_model), ("comparator", series_comp)):
            log.info("time head %s: %s on %s data (%d seeds)", config_key, da_model, method, len(series))
            fit = fit_configuration(series, th.target_turns, model=da_model, lam=th.lam,
                                    chains=th.chains, warmup=th.warmup, draws=th.draws,
                                    seed=cfg.train.seed)
            for i, pid in enumerate(sel.pair_id):
                row = {"pair_id": pid, "config_id": config_id, "ood_family": ood,
                       "split": sel.split.iloc[i], "da_model": da_model, "method": method,
                       "rho_median": float(fit["rho_median"][i]),
                       "kappa_median": float(fit["kappa_median"][i]),
                       "n_divergent": fit["n_divergent"]}
                for j, t in enumerate(th.target_turns):
                    row[f"target_turn_{j}"] = int(t)
                    lo, med, hi = fit["da_quantiles"][i, j]
                    row[f"da_q05_{j}"], row[f"da_q50_{j}"], row[f"da_q95_{j}"] = lo, med, hi
                rows.append(row)
    io.write_table(pd.DataFrame(rows), out, cfg, kind="timehead")


def merge_tables(cfg: StudyConfig, inputs, out, kind: str) -> None:
    import pandas as pd

    io.write_table(pd.concat([io.read_table(p) for p in inputs], ignore_index=True), out, cfg,
                   kind=kind)


# ---------------------------------------------------------------- evaluation
def experiment(cfg: StudyConfig, key: str, out_json, out_md) -> None:
    from henonda.evaluate import Experiments, section_markdown

    df = Experiments(cfg, cfg.results_dir).table(key)
    io.write_json(out_json, {"experiment": key, "records": df.to_dict("records")}, cfg,
                  kind="experiment")
    Path(out_md).write_text(section_markdown(key, df))


def report(cfg: StudyConfig, exp_dir, out_md, out_json) -> None:
    import pandas as pd

    from henonda.config import config_hash
    from henonda.evaluate import SECTIONS, go_no_go, report_markdown

    exp_dir = Path(exp_dir)
    tables = {k: pd.DataFrame(io.read_json(exp_dir / f"{k}.json")["records"]) for k in SECTIONS}
    sections = {k: (exp_dir / f"{k}.md").read_text() for k in SECTIONS}
    gng = go_no_go(cfg, tables["E1"], tables["E3"], tables["E4"], tables["E7"])
    header = {"config hash": config_hash(cfg), "study commit": io.study_commit(),
              "xtrack commit": io.xtrack_commit(), "context": cfg.context}
    Path(out_md).write_text(report_markdown(cfg, sections, gng, header))
    io.write_json(out_json, {"go_no_go": gng.to_dict("records"),
                             "experiments": {k: t.to_dict("records") for k, t in tables.items()}},
                  cfg, kind="report")
