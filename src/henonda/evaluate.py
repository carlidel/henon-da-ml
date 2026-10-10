"""Experiments E1 to E7, metrics, report and go/no-go table.

The plan names experiments E1-E7 "from the Hénon pilot tab", which is not in
the repository; they are mapped one to one onto the seven metrics of the
plan's validation table (docs/assumptions.md):

E1 integrated Brier score (orbit), E2 time-dependent concordance (orbit),
E3 angular DA at the label horizon: MAE against the replica noise floor,
E4 coverage of the 90 % conformal intervals (angle and pair),
E5 Spearman correlation of worst-seed DA (configuration),
E6 false-accept rate at a DA threshold (configuration),
E7 time-head error at the target turns (pair).

Each experiment is scored on the test split and separately on every
out-of-distribution family. The go/no-go criteria are provisional
(``evaluate.go_*`` in the config).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

ORBIT_MODELS = ("fli_threshold", "lightgbm", "survnet_raw", "survnet")
DA_MODELS = ("fli_threshold", "lightgbm", "knob", "knob_seed", "survnet")
OOD_FAMILIES = ("tune_box", "strong_mod", "fresh_seeds", "new_element")


def groups(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Test split and each OOD family."""
    out = {"test": df[df.split == "test"]}
    for fam in OOD_FAMILIES:
        out[f"ood:{fam}"] = df[(df.split == "ood") & (df.ood_family == fam)]
    return out


def _fmt(v, digits=3):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "n/a" if v is None or math.isnan(v) else ("inf" if v > 0 else "-inf")
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return f"{v:.{digits}g}"


def md_table(rows: list[dict], cols: list[str]) -> str:
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(_fmt(r.get(c)) if not isinstance(r.get(c), str)
                                         else r.get(c) for c in cols) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------- orbit-level
def integrated_brier(s_pred: np.ndarray, surv: np.ndarray, horizons) -> float:
    """Mean over orbits of the Brier score integrated over log t (trapezoid),
    normalised by the log-time span. No censoring before the label horizon,
    so no inverse-probability weights are needed."""
    if len(s_pred) == 0:
        return float("nan")
    b = ((s_pred - surv) ** 2).mean(axis=0)
    lt = np.log(np.asarray(horizons, float))
    if len(lt) == 1:
        return float(b[0])
    return float(np.trapezoid(b, lt) / (lt[-1] - lt[0]))


def td_concordance(s_pred: np.ndarray, time: np.ndarray, event: np.ndarray, edges,
                   max_pairs: int = 1_000_000, seed: int = 0) -> float:
    """Antolini's time-dependent concordance on a random sample of pairs.

    A pair (i, j) is comparable when i is lost before j's time; it is
    concordant when S_i < S_j at the horizon of i's bin (ties count 1/2).
    """
    n = len(time)
    if n < 2:
        return float("nan")
    gen = np.random.default_rng(seed)
    m = min(max_pairs, n * (n - 1))
    i = gen.integers(0, n, m)
    j = gen.integers(0, n, m)
    comp = event[i] & (time[i] < time[j])
    if not comp.any():
        return float("nan")
    i, j = i[comp], j[comp]
    k = np.clip(np.searchsorted(edges, time[i], side="right") - 1, 0, s_pred.shape[1] - 1)
    si, sj = s_pred[i, k], s_pred[j, k]
    return float(np.mean((si < sj) + 0.5 * (si == sj)))


def orbit_metrics(preds: dict[str, pd.DataFrame], targets: pd.DataFrame, spec: dict):
    """E1 and E2 per model and group."""
    k = len(spec["horizons"])
    s_cols = [f"s_{i}" for i in range(k)]
    key = ["pair_id", "angle_index", "radius_index"]
    tg = targets[~targets.early_lost]
    rows = []
    for name, grp in groups(tg).items():
        for m, pdf in preds.items():
            j = grp.merge(pdf[key + s_cols], on=key, how="inner")
            s = j[s_cols].to_numpy()
            y = j[[f"surv_{i}" for i in range(k)]].to_numpy()
            rows.append({"group": name, "model": m, "n_orbits": len(j),
                         "ibs": integrated_brier(s, y, spec["horizons"]),
                         "c_td": td_concordance(s, j.time.to_numpy(), j.event.to_numpy(),
                                                np.asarray(spec["edges"]))})
    return pd.DataFrame(rows)


def calibrated_orbit_predictions(survnet: pd.DataFrame, temps) -> pd.DataFrame:
    from henonda.aggregate import survival_from_logits

    k = len(temps)
    out = survnet.copy()
    s = survival_from_logits(survnet[[f"logit_{i}" for i in range(k)]].to_numpy() / np.asarray(temps))
    for i in range(k):
        out[f"s_{i}"] = s[:, i]
    return out


# ---------------------------------------------------------------- DA-level
def replica_floor(replicas: dict, labels: dict, horizon: int) -> dict:
    """Noise floor of angular DA at the label horizon from the replicas.

    For every copy, the tracked angular DA is recomputed with the copy's
    outcome in place of the original orbit's; the floor of a line is the mean
    |delta DA| over the copies of its replicated orbits (0 if none).
    """
    from henonda.aggregate import connected_da, survives

    ai = labels["grid_angle_index"]
    na = int(ai.max()) + 1
    nr = len(ai) // na
    r = labels["grid_r"].reshape(na, nr)
    s0 = survives(labels["lost_turn"], horizon).reshape(na, nr)
    base = connected_da(r, s0)
    deltas = {a: [] for a in range(na)}
    for o, lost_c in zip(replicas["orbit_index"], replicas["lost_turn"]):
        a, ri = divmod(int(o), nr)
        for lt in lost_c:
            s = s0[a].copy()
            s[ri] = survives(np.array([lt]), horizon)[0]
            deltas[a].append(abs(connected_da(r[a], s) - base[a]))
    return {a: (float(np.mean(v)) if v else 0.0) for a, v in deltas.items()}


def da_metrics(angular: pd.DataFrame, pair: pd.DataFrame, k_last: int, floors: dict,
               grid_step: float, q: float = 0.2):
    """E3 (MAE vs floor), E4 (coverage), E5 (Spearman worst seed), E6 (false accepts)."""
    from scipy.stats import spearmanr

    col = f"da_{k_last}"
    e3, e4, e5, e6 = [], [], [], []
    trk_a = angular[angular.model == "tracked"].set_index(["pair_id", "angle_index"])[col]
    trk_p = pair[pair.model == "tracked"].set_index("pair_id")[col]
    test_tracked = trk_p[pair[pair.model == "tracked"].set_index("pair_id").split == "test"]
    theta = float(np.quantile(test_tracked, q)) if len(test_tracked) else float("nan")
    for name, grp in groups(angular).items():
        lines = grp[grp.model == "tracked"]
        floor = float(np.mean([floors.get((p, a), 0.0) for p, a in
                               zip(lines.pair_id, lines.angle_index)])) if len(lines) else math.nan
        for m in DA_MODELS:
            g = grp[grp.model == m].set_index(["pair_id", "angle_index"])
            if not len(g):
                continue
            err = np.abs(g[col] - trk_a.loc[g.index])
            e3.append({"group": name, "model": m, "n_lines": len(g), "mae": float(err.mean()),
                       "replica_floor": floor, "grid_step": grid_step,
                       "mae_over_floor": float(err.mean()) / max(floor, grid_step)})
        sn = grp[grp.model == "survnet"].set_index(["pair_id", "angle_index"])
        if len(sn):
            t = trk_a.loc[sn.index]
            e4.append({"group": name, "level": "angle", "n": len(sn),
                       "coverage": float(np.mean((t >= sn.lo_last) & (t <= sn.hi_last))),
                       "mean_width": float(np.mean(sn.hi_last - sn.lo_last))})
    for name, grp in groups(pair).items():
        sn = grp[grp.model == "survnet"].set_index("pair_id")
        if len(sn):
            t = trk_p.loc[sn.index]
            e4.append({"group": name, "level": "pair", "n": len(sn),
                       "coverage": float(np.mean((t >= sn.lo_last) & (t <= sn.hi_last))),
                       "mean_width": float(np.mean(sn.hi_last - sn.lo_last))})
        tr = grp[grp.model == "tracked"].groupby("config_id")[col].min()
        for m in DA_MODELS:
            pm = grp[grp.model == m].groupby("config_id")[col].min()
            if not len(pm):
                continue
            pm = pm.loc[tr.index]
            rho = (float(spearmanr(pm, tr).statistic) if len(tr) >= 3 and tr.nunique() > 1
                   and pm.nunique() > 1 else float("nan"))
            e5.append({"group": name, "model": m, "n_configs": len(tr), "spearman": rho})
            bad = tr < theta
            fa = (pm >= theta) & bad
            e6.append({"group": name, "model": m, "threshold": theta, "n_bad": int(bad.sum()),
                       "false_accepts": int(fa.sum()),
                       "false_accept_rate": float(fa.sum() / bad.sum()) if bad.sum() else math.nan})
    return pd.DataFrame(e3), pd.DataFrame(e4), pd.DataFrame(e5), pd.DataFrame(e6)


def timehead_metrics(fits: pd.DataFrame, truth: dict[tuple[str, int], float]) -> pd.DataFrame:
    """E7: relative error of the posterior median and 90 % interval coverage at
    each target turn with a tracked long/gold label."""
    rows = []
    n_t = len([c for c in fits.columns if c.startswith("target_turn_")])
    for name, grp0 in groups(fits).items():
        for da_model in sorted(fits.da_model.unique()):
            grp = grp0[grp0.da_model == da_model]
            for method in ("model", "comparator"):
                g = grp[grp.method == method]
                for j in range(n_t):
                    errs, cov = [], []
                    for _, r in g.iterrows():
                        t = truth.get((r.pair_id, int(r[f"target_turn_{j}"])))
                        if t is None or not t > 0:
                            continue
                        errs.append(abs(r[f"da_q50_{j}"] - t) / t)
                        cov.append(r[f"da_q05_{j}"] <= t <= r[f"da_q95_{j}"])
                    turn = int(g[f"target_turn_{j}"].iloc[0]) if len(g) else None
                    rows.append({"group": name, "da_model": da_model, "method": method,
                                 "target_turn": turn, "n_pairs": len(errs),
                                 "median_rel_error": float(np.median(errs)) if errs else math.nan,
                                 "coverage_90": float(np.mean(cov)) if cov else math.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- go / no-go
def go_no_go(cfg, e1: pd.DataFrame, e3: pd.DataFrame, e4: pd.DataFrame, e7: pd.DataFrame):
    ev = cfg.evaluate

    def status(ok):
        return "n/a" if ok is None else ("PASS" if ok else "FAIL")

    out = []
    sn = e1[(e1.group == "test") & (e1.model == "survnet")]
    lg = e1[(e1.group == "test") & (e1.model == "lightgbm")]
    ok = None
    if len(sn) and len(lg) and np.isfinite(sn.ibs.iloc[0]) and np.isfinite(lg.ibs.iloc[0]):
        ok = bool(sn.ibs.iloc[0] < lg.ibs.iloc[0] - ev.go_ibs_margin)
    out.append({"criterion": "G1 survival network beats LightGBM (test IBS)",
                "value": f"{_fmt(sn.ibs.iloc[0] if len(sn) else None)} vs "
                         f"{_fmt(lg.ibs.iloc[0] if len(lg) else None)}",
                "threshold": f"lower by > {ev.go_ibs_margin}", "status": status(ok)})
    r = e3[(e3.group == "test") & (e3.model == "survnet")]
    ok = None if not len(r) or not np.isfinite(r.mae_over_floor.iloc[0]) else bool(
        r.mae_over_floor.iloc[0] <= ev.go_da_mae_over_floor)
    out.append({"criterion": "G2 angular DA MAE at the label horizon near the noise floor (test)",
                "value": _fmt(r.mae_over_floor.iloc[0] if len(r) else None) + " x floor",
                "threshold": f"<= {ev.go_da_mae_over_floor} x max(replica floor, grid step)",
                "status": status(ok)})
    c = e4[e4.group == "test"]
    finite = len(c) and np.all(np.isfinite(c.coverage)) and np.all(np.isfinite(c.mean_width))
    ok = None if not finite else bool(
        np.all(np.abs(c.coverage - (1 - ev.conformal_alpha)) <= ev.go_coverage_tolerance))
    out.append({"criterion": "G3 conformal coverage, angle and pair (test)",
                "value": ", ".join(f"{lv} {_fmt(v)}" for lv, v in zip(c.level, c.coverage)),
                "threshold": f"{1 - ev.conformal_alpha} +- {ev.go_coverage_tolerance} "
                             "(n/a if the calibration set is too small: infinite intervals)",
                "status": status(ok)})
    t = e7[(e7.group == "test")]
    if len(t) and "da_model" in t:
        t = t[t.da_model == cfg.timehead.primary]
    ok, value = None, "n/a"
    if len(t):
        last = t.target_turn.max()
        mm = t[(t.method == "model") & (t.target_turn == last)].median_rel_error
        cc = t[(t.method == "comparator") & (t.target_turn == last)].median_rel_error
        if len(mm) and len(cc) and np.isfinite(mm.iloc[0]) and np.isfinite(cc.iloc[0]):
            ok = bool(mm.iloc[0] <= ev.go_timehead_ratio * cc.iloc[0])
            value = (f"{cfg.timehead.primary}: {_fmt(mm.iloc[0])} vs comparator "
                     f"{_fmt(cc.iloc[0])} at {_fmt(int(last))}")
    out.append({"criterion": "G4 time-head error at the last target vs tracked-DA comparator (test)",
                "value": value, "threshold": f"<= {ev.go_timehead_ratio} x comparator",
                "status": status(ok)})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- driver
SECTIONS = {
    "E1": "E1. Integrated Brier score, feature to label horizon (orbit)",
    "E2": "E2. Time-dependent concordance (orbit)",
    "E3": "E3. Angular DA at the label horizon: MAE against the replica noise floor",
    "E4": "E4. Coverage of the 90 % conformal intervals (angle and pair)",
    "E5": "E5. Spearman correlation of worst-seed DA (configuration)",
    "E6": "E6. False-accept rate at the DA threshold (configuration)",
    "E7": "E7. Time-head error at the target turns (pair)",
}


class Experiments:
    """Lazily computed experiment tables of one results directory."""

    def __init__(self, cfg, results_dir):
        from henonda import io

        self.cfg, self.root, self.io = cfg, Path(results_dir), io
        self.targets = io.read_table(self.root / "dataset" / "targets.parquet")
        self.spec = io.read_json(self.root / "dataset" / "transforms.json")
        self.pairs = io.read_table(self.root / "pairs.parquet")
        self._cache = {}

    def _orbit(self):
        if "orbit" not in self._cache:
            io, root = self.io, self.root
            calib = io.read_json(root / "aggregate" / "calibration.json")
            preds = {m: io.read_table(root / "predictions" / f"{m}.parquet")
                     for m in ("fli_threshold", "lightgbm")}
            sn = io.read_table(root / "predictions" / "survnet.parquet")
            preds["survnet_raw"] = sn
            preds["survnet"] = calibrated_orbit_predictions(sn, calib["temperatures"])
            self._cache["orbit"] = orbit_metrics(preds, self.targets, self.spec)
        return self._cache["orbit"]

    def _da(self):
        if "da" not in self._cache:
            from henonda.grid import band_fractions

            io, root = self.io, self.root
            angular = io.read_table(root / "aggregate" / "angular_da.parquet")
            pair = io.read_table(root / "aggregate" / "pair_da.parquet")
            floors = {}
            for p in self.pairs[self.pairs.split.isin(["test", "ood"])].pair_id:
                lab = io.read_npz(root / "labels" / f"{p}.npz")
                rep = io.read_npz(root / "replicas" / f"{p}.npz")
                for a, v in replica_floor(rep, lab, self.spec["label_turns"]).items():
                    floors[(p, a)] = v
            frac, deep = band_fractions(self.cfg)
            r_edge = self.targets.groupby(["pair_id", "angle_index"]).r.max() / frac[-1]
            grid_step = float(np.mean(np.diff(frac[~deep]))) * float(r_edge.mean())
            self._cache["da"] = da_metrics(angular, pair, len(self.spec["horizons"]) - 1, floors,
                                           grid_step, self.cfg.evaluate.false_accept_quantile)
        return self._cache["da"]

    def _timehead(self):
        truth = {}
        p = self.pairs
        for pid in p[p["long"] | p["gold"]].pair_id:
            for stage in ("long", "gold"):
                path = self.root / stage / f"{pid}.npz"
                if self.io.exists(path):
                    d = self.io.read_npz(path)
                    for t, v in zip(d["da_turns"], d["da_pair"]):
                        truth[(pid, int(t))] = float(v)
        return timehead_metrics(self.io.read_table(self.root / "timehead" / "fits.parquet"), truth)

    def table(self, key: str) -> pd.DataFrame:
        if key == "E1":
            return self._orbit()[["group", "model", "n_orbits", "ibs"]]
        if key == "E2":
            return self._orbit()[["group", "model", "n_orbits", "c_td"]]
        if key in ("E3", "E4", "E5", "E6"):
            return self._da()[int(key[1]) - 3]
        if key == "E7":
            return self._timehead()
        raise KeyError(key)


def section_markdown(key: str, df: pd.DataFrame) -> str:
    return f"## {SECTIONS[key]}\n\n" + (md_table(df.to_dict("records"), list(df.columns))
                                        if len(df) else "No data.") + "\n"


def report_markdown(cfg, sections: dict[str, str], gonogo: pd.DataFrame, header: dict) -> str:
    lines = [f"# Hénon exploration report: preset `{cfg.name}`", ""]
    lines += [f"- {k}: `{v}`" for k, v in header.items()]
    if cfg.name in ("smoke", "stage0"):
        lines += ["", "> Smoke-scale run: the numbers below only prove that every file is "
                  "produced, validated and consumed; they carry no physics or ML meaning."]
    lines += ["", "## Go / no-go", "", md_table(gonogo.to_dict("records"), list(gonogo.columns)),
              "", "Criteria are provisional (docs/assumptions.md, task 15).", ""]
    lines += [sections[k] for k in SECTIONS]
    return "\n".join(lines)
