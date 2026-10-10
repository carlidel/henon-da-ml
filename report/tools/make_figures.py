#!/usr/bin/env python3
"""Render the figures of a report iteration from a results directory.

    python report/tools/make_figures.py results/<preset> report/iterations/<name> \
        [--bench results/stage0/bench.json] [--only stability-maps da-curves ...]

Writes ``<iteration>/figures/<name>.pdf`` with the names the template looks
for (``figures/README.md`` of the iteration) plus a few status figures, and
``<iteration>/figures/figures.json`` with the numbers quoted in the captions.
The results directory may be incomplete: a figure whose inputs are missing is
skipped with a message, and partial inputs (some pairs only) are plotted as
they are, with the counts in ``figures.json``.

| Figure | Inputs |
| --- | --- |
| ``stability-maps`` | ``pairs.parquet``, ``labels/`` |
| ``edge-vs-eps`` | ``pairs.parquet``, ``coarse/``, ``labels/`` |
| ``da-curves`` | ``labels/``, ``long/``, ``gold/`` |
| ``indicator-separation`` | ``dataset/targets.parquet``, ``orbits/`` |
| ``feature-importance`` | ``models/lightgbm/``, ``dataset/transforms.json`` |
| ``reliability`` | ``predictions/``, ``aggregate/calibration.json``, targets |
| ``da-parity`` | ``aggregate/angular_da.parquet`` |
| ``da-tune-maps`` | ``pairs.parquet``, ``labels/``, ``aggregate/pair_da.parquet``, ``report/E6.json`` |
| ``da-tune-scan`` | ``scan_da.parquet`` of ``workflow/tune_scan.py`` (``--tune-scan``), ``report/E6.json`` |
| ``timehead-curves``, ``rho-kappa`` | ``timehead/fits.parquet``, ``long/``, ``gold/`` |
| ``generation-progress`` | file counts of every stage |
| ``loss-times`` | ``dataset/targets.parquet`` |
| ``training-curves`` | ``models/survnet/history.json`` or ``logs/train/survnet.log`` |
| ``metric-summary`` | ``report/E1.json``, ``report/E2.json`` |
| ``throughput`` | ``bench.json`` |
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# ---------------------------------------------------------------- style
# One palette for every figure. Categorical colours are assigned to entities
# in a fixed order (a family or a model keeps its colour in every figure);
# magnitudes use one blue ramp, light to dark.
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"
FAMILY_COLOR = {"A": BLUE, "B": ORANGE, "tune_box": AQUA, "strong_mod": YELLOW,
                "fresh_seeds": MAGENTA, "new_element": GREEN}
FAMILY_NAME = {"A": "A (single map)", "B": "B (chain)", "tune_box": "OOD: tune box",
               "strong_mod": "OOD: strong modulation", "fresh_seeds": "OOD: fresh seeds",
               "new_element": "OOD: new element"}
MODEL_COLOR = {"survnet": BLUE, "lightgbm": ORANGE, "fli_threshold": AQUA, "knob": YELLOW,
               "knob_seed": MAGENTA, "survnet_raw": GREEN}
MODEL_NAME = {"survnet": "Survival net", "survnet_raw": "Survival net (raw)", "lightgbm": "LightGBM",
              "fli_threshold": "FLI threshold", "knob": "Knob regressor",
              "knob_seed": "Knob regressor + seed"}
GROUPS = ["test", "ood:tune_box", "ood:strong_mod", "ood:fresh_seeds", "ood:new_element"]
GROUP_NAME = {"test": "Test", "ood:tune_box": "Tune box", "ood:strong_mod": "Strong mod.",
              "ood:fresh_seeds": "Fresh seeds", "ood:new_element": "New element"}
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
# magnitude of an error, whatever its sign: neutral at zero, darker red with size
SEQ_RED = LinearSegmentedColormap.from_list(
    "seq_red", ["#f0efec", "#f3c9c8", "#e9807f", "#c93433", "#8f1f1f", "#561010"])
# polarity around a reference value: red below, blue above, neutral grey at the reference
DIV = LinearSegmentedColormap.from_list(
    "div_red_blue", ["#8f1f1f", "#e34948", "#f0efec", "#3987e5", "#104281"])
WIDTH = 6.3  # inches: the text width of the report

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "text.color": INK, "axes.labelcolor": INK2,
    "axes.titlecolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.5, "lines.solid_capstyle": "round",
    "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 300, "pdf.fonttype": 42,
    "axes.titlelocation": "left",
})


class Skip(Exception):
    """A figure cannot be drawn from what the results directory holds."""


def need(path: Path) -> Path:
    if not path.exists() or (path.is_dir() and not any(path.iterdir())):
        raise Skip(f"missing {path.name}")
    return path


def family_key(row) -> str:
    return row["ood_family"] if row["ood_family"] else row["family"]


def legend_handles(mapping: dict, names: dict, keys, marker="o"):
    from matplotlib.lines import Line2D

    return [Line2D([], [], marker=marker, ls="" if marker else "-", color=mapping[k], markersize=5,
                   markeredgecolor=SURFACE, markeredgewidth=0.6, label=names.get(k, k)) for k in keys]


def bottom_legend(fig, handles, labels=None, ncol=3, space=0.2):
    """Legend in its own band under the axes (never over the data or the axis titles)."""
    fig.tight_layout()
    fig.subplots_adjust(bottom=fig.subplotpars.bottom + space)
    kw = dict(loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, 0.0))
    if labels is None:
        fig.legend(handles=handles, **kw)
    else:
        fig.legend(handles, labels, **kw)


def log_turn_ticks(ax, axis="x", lo=3, hi=9):
    ticks = list(range(lo, hi + 1))
    getattr(ax, f"set_{axis}ticks")(ticks)
    getattr(ax, f"set_{axis}ticklabels")([rf"$10^{{{t}}}$" for t in ticks])


# ---------------------------------------------------------------- readers
class Results:
    def __init__(self, root: Path):
        self.root = root
        self._cache = {}

    def pairs(self) -> pd.DataFrame:
        if "pairs" not in self._cache:
            p = pd.read_parquet(need(self.root / "pairs.parquet"))
            p["fam"] = [family_key(r) for _, r in p[["family", "ood_family"]].iterrows()]
            self._cache["pairs"] = p
        return self._cache["pairs"]

    def npz(self, stage: str, pair: str):
        from henonda import io  # on disk, or in the HDF5 archive of the results directory

        f = self.root / stage / f"{pair}.npz"
        return io.read_npz(f) if io.exists(f) else None

    def have(self, stage: str, ext="npz") -> set[str]:
        from henonda import io

        return set(io.stage_pairs(self.root, stage))

    def orbits(self, pair: str, columns=None) -> pd.DataFrame:
        from henonda import io

        t = io.read_table(self.root / "orbits" / f"{pair}.parquet")
        return t if columns is None else t[columns]

    def targets(self) -> pd.DataFrame:
        if "targets" not in self._cache:
            self._cache["targets"] = pd.read_parquet(need(self.root / "dataset" / "targets.parquet"))
        return self._cache["targets"]

    def transforms(self) -> dict:
        return json.loads(need(self.root / "dataset" / "transforms.json").read_text())

    def da_curve(self, pair: str):
        """Tracked pair DA(N) joined over labels, long and gold: (turns, da, last stage)."""
        turns, da, last = [], [], None
        for stage in ("labels", "long", "gold"):
            d = self.npz(stage, pair)
            if d is None:
                continue
            t, v = np.asarray(d["da_turns"], float), np.asarray(d["da_pair"], float)
            keep = t > (turns[-1] if turns else 0)
            turns += list(t[keep])
            da += list(v[keep])
            last = stage
        return np.array(turns), np.array(da), last


# ---------------------------------------------------------------- figures
def fig_stability_maps(res: Results, out: dict):
    """Loss turn over the (x, y) grid of the band, three pairs at increasing epsilon."""
    p = res.pairs()
    have = res.have("labels")
    base = p[(p.fam == "A") & p.pair_id.isin(have)]
    if base.empty:
        raise Skip("no labels of family A")
    chosen = [base.iloc[(base.eps - e).abs().argmin()] for e in (0.0, 16.0, 64.0)]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.45), sharex=True, sharey=True)
    horizon = None
    for ax, row in zip(axes, chosen):
        d = res.npz("labels", row.pair_id)
        horizon = int(d["horizon"])
        lost = np.asarray(d["lost_turn"], float)
        alive = lost < 0
        x, y = np.asarray(d["grid_x0"]), np.asarray(d["grid_y0"])
        sc = ax.scatter(x[~alive], y[~alive], c=np.log10(np.maximum(lost[~alive], 1)), s=3.2,
                        cmap=SEQ, vmin=1, vmax=np.log10(horizon), linewidths=0, rasterized=True)
        ax.scatter(x[alive], y[alive], c=GRID, s=3.2, linewidths=0, rasterized=True)
        ax.set_title(rf"{row.pair_id}, $\varepsilon$ = {row.eps:.1f}")
        ax.set_aspect("equal")
        ax.set_xlabel("$x_0$")
        ax.grid(False)
    axes[0].set_ylabel("$y_0$")
    cb = fig.colorbar(sc, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("loss turn")
    cb.set_ticks(range(1, int(np.log10(horizon)) + 1))
    cb.set_ticklabels([rf"$10^{{{t}}}$" for t in range(1, int(np.log10(horizon)) + 1)])
    cb.outline.set_visible(False)
    out["pairs"] = [r.pair_id for r in chosen]
    out["note"] = "grey points survive the label horizon"
    return fig


def fig_edge_vs_eps(res: Results, out: dict):
    """Coarse edge and tracked DA at the label horizon against the modulation amplitude."""
    p = res.pairs()
    rows = []
    for r in p.itertuples():
        c, lab = res.npz("coarse", r.pair_id), res.npz("labels", r.pair_id)
        if c is None or lab is None:
            continue
        rows.append((r.fam, r.eps, float(np.nanmean(c["r_edge"])), float(lab["da_pair"][-1])))
    if not rows:
        raise Skip("no pair with coarse and labels")
    d = pd.DataFrame(rows, columns=["fam", "eps", "edge", "da"])
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7), sharex=True, sharey=True)
    fams = [f for f in FAMILY_COLOR if (d.fam == f).any()]
    for ax, col, title in zip(axes, ("edge", "da"), ("Coarse edge $r_e$ (mean over angles)",
                                                    "Tracked pair DA at the label horizon")):
        for f in fams:
            s = d[d.fam == f]
            ax.scatter(s.eps, s[col], s=7, color=FAMILY_COLOR[f], edgecolors=SURFACE, linewidths=0.25,
                       alpha=0.85, rasterized=True)
        ax.set_xscale("symlog", linthresh=1.0)
        ax.set_xticks([0, 1, 10, 100])
        ax.set_xticklabels(["0", "1", "10", "100"])
        ax.set_xlabel(r"modulation amplitude $\varepsilon$")
        ax.set_title(title)
    axes[0].set_ylabel("radius (normalised)")
    bottom_legend(fig, legend_handles(FAMILY_COLOR, FAMILY_NAME, fams))
    out["n_pairs"] = len(d)
    return fig


def fig_da_curves(res: Results, out: dict):
    """Tracked pair DA(N) of the pairs with long labels, relative to DA at 10^4 turns."""
    p = res.pairs()
    long_pairs = p[p["long"] & p.pair_id.isin(res.have("long"))]
    if long_pairs.empty:
        raise Skip("no long labels yet")
    gold = res.have("gold")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.8), sharex=True)
    n_gold = 0
    fams = [f for f in FAMILY_COLOR if (long_pairs.fam == f).any()]
    for r in long_pairs.itertuples():
        t, da, _ = res.da_curve(r.pair_id)
        ok = da > 0
        if ok.sum() < 3:
            continue
        ref = np.interp(4.0, np.log10(t[ok]), da[ok])
        is_gold = r.pair_id in gold
        n_gold += is_gold
        kw = dict(color=FAMILY_COLOR[r.fam], lw=1.6 if is_gold else 0.6, alpha=1.0 if is_gold else 0.35,
                  zorder=3 if is_gold else 2)
        axes[0].plot(np.log10(t[ok]), da[ok], **kw)
        axes[1].plot(np.log10(t[ok]), da[ok] / ref, **kw)
    axes[0].set_title("Pair DA")
    axes[0].set_ylabel("DA (normalised)")
    axes[1].set_title(r"Pair DA relative to DA($10^4$)")
    for ax in axes:
        ax.set_xlabel("turns $N$")
        log_turn_ticks(ax, lo=3, hi=9)
        ax.set_xlim(3, 9.05)
    bottom_legend(fig, legend_handles(FAMILY_COLOR, FAMILY_NAME, fams, marker=None))
    out.update(n_long=int(len(long_pairs)), n_long_design=int(p["long"].sum()), n_gold=int(n_gold),
               n_gold_design=int(p["gold"].sum()), note="thick lines reach the gold horizon")
    return fig


INDICATORS = [("fli_birkhoff_s{last}", "Birkhoff FLI", True), ("sali_s{last}", "SALI", True),
              ("gali4_s{last}", r"GALI$_4$", True), ("rem_h{lastrem}", "REM", True),
              ("tune_diffusion", "log$_{10}$ tune diffusion", False),
              ("lyap_slope", "Lyapunov slope", True)]


def _auc(score: np.ndarray, positive: np.ndarray) -> float:
    """Area under the ROC curve of ``score`` for the class ``positive`` (ties averaged)."""
    from scipy.stats import rankdata

    ok = np.isfinite(score)
    score, positive = score[ok], positive[ok]
    n1, n0 = int(positive.sum()), int((~positive).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fig_indicator_separation(res: Results, out: dict, max_pairs=160):
    """Indicators at the feature horizon for test orbits lost before / alive at the label horizon."""
    t = res.targets()
    t = t[(t.split == "test") & ~t.early_lost]
    pairs = sorted(set(t.pair_id) & res.have("orbits", "parquet"))[:max_pairs]
    if not pairs:
        raise Skip("no orbits of the test split")
    first = res.orbits(pairs[0])
    last = max(int(m.group(1)) for c in first.columns if (m := re.fullmatch(r"fli_s(\d+)", c)))
    lastrem = max(int(m.group(1)) for c in first.columns if (m := re.fullmatch(r"rem_h(\d+)", c)))
    specs = [(c.format(last=last, lastrem=lastrem), name, lg) for c, name, lg in INDICATORS]
    cols = ["pair_id", "orbit_index"] + [c for c, _, _ in specs if c in first.columns]
    orb = pd.concat([res.orbits(pid, cols) for pid in pairs])
    d = orb.merge(t[["pair_id", "orbit_index", "event"]], on=["pair_id", "orbit_index"])
    lost = d.event.to_numpy(bool)
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.9))
    out["auc"] = {}
    for ax, (col, name, use_log) in zip(axes.ravel(), specs):
        if col not in d:
            ax.set_visible(False)
            continue
        v = d[col].to_numpy(float)
        if use_log:
            v = np.log10(np.where(v > 0, v, np.nan))
        ok = np.isfinite(v)
        lo, hi = np.nanquantile(v[ok], [0.002, 0.998])
        bins = np.linspace(lo, hi, 60)
        for mask, color, label in ((~lost, BLUE, "alive"), (lost, ORANGE, "lost")):
            ax.hist(v[ok & mask], bins=bins, density=True, histtype="stepfilled", color=color, alpha=0.12)
            ax.hist(v[ok & mask], bins=bins, density=True, histtype="step", color=color, lw=1.3,
                    label=label)
        auc = _auc(v, lost)
        auc = max(auc, 1 - auc)
        out["auc"][col] = round(auc, 4)
        ax.set_title(name)
        ax.set_title(f"AUC {auc:.3f}", loc="right", color=INK2, fontsize=8)
        ax.set_xlabel("log$_{10}$ value" if use_log else "value")
        ax.set_yticks([])
        ax.grid(False)
    h, lab = axes[0, 0].get_legend_handles_labels()
    bottom_legend(fig, h, [f"{x} at the label horizon" for x in lab], ncol=2, space=0.09)
    out.update(n_orbits=int(len(d)), n_pairs=len(pairs), n_lost=int(lost.sum()))
    return fig


def fig_feature_importance(res: Results, out: dict, top=20):
    """Gain importance of the LightGBM baseline, summed over the horizons."""
    import lightgbm as lgb

    files = sorted(need(res.root / "models" / "lightgbm").glob("horizon*.txt"))
    if not files:
        raise Skip("no LightGBM model files")
    spec = res.transforms()
    gain = None
    for f in files:
        g = lgb.Booster(model_file=str(f)).feature_importance("gain").astype(float)
        gain = g if gain is None else gain + g
    names = (list(spec["orbit"]["columns"]) + [f"{c} (missing)" for c in spec["orbit"]["mask_columns"]]
             + list(spec["map"]["columns"]) + [f"{c} (missing)" for c in spec["map"]["mask_columns"]])
    if len(names) != len(gain):
        names = [f"feature {i}" for i in range(len(gain))]
    n_orbit = len(spec["orbit"]["columns"]) + len(spec["orbit"]["mask_columns"])
    share = gain / gain.sum()
    order = np.argsort(share)[::-1][:top][::-1]
    fig, ax = plt.subplots(figsize=(WIDTH * 0.8, 3.9))
    colors = [BLUE if i < n_orbit else ORANGE for i in order]
    ax.barh(range(len(order)), share[order], height=0.62, color=colors)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([names[i] for i in order])
    ax.set_xlabel("share of total gain (all horizons)")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=BLUE, label="orbit feature"), Patch(color=ORANGE, label="map feature")],
              loc="lower right")
    out.update(n_models=len(files), orbit_share=round(float(share[:n_orbit].sum()), 4),
               map_share=round(float(share[n_orbit:].sum()), 4),
               top=[names[i] for i in order[::-1][:5]],
               note="LightGBM only: the permutation importance of the survival network is not computed")
    fig.tight_layout()
    return fig


def _test_predictions(res: Results, model: str) -> pd.DataFrame:
    pred = pd.read_parquet(need(res.root / "predictions" / f"{model}.parquet"))
    t = res.targets()
    t = t[(t.split == "test") & ~t.early_lost]
    surv = [c for c in t.columns if re.fullmatch(r"surv_\d+", c)]
    return pred.merge(t[["pair_id", "angle_index", "radius_index"] + surv],
                      on=["pair_id", "angle_index", "radius_index"])


def fig_reliability(res: Results, out: dict, n_bins=15):
    """Predicted against observed survival on the test split at three horizons."""
    spec = res.transforms()
    horizons = spec["horizons"]
    ks = [0, len(horizons) // 2, len(horizons) - 1]
    series = {}
    raw = _test_predictions(res, "survnet")
    series["survnet_raw"] = raw
    cal_file = res.root / "aggregate" / "calibration.json"
    if cal_file.exists():
        try:
            from henonda.evaluate import calibrated_orbit_predictions

            temps = json.loads(cal_file.read_text())["temperatures"]
            cal = calibrated_orbit_predictions(raw, temps)
            for k in range(len(horizons)):
                cal[f"surv_{k}"] = raw[f"surv_{k}"].to_numpy()
            series["survnet"] = cal
        except Exception as exc:  # the calibrated curve is optional
            out["calibration_error"] = str(exc)
    if (res.root / "predictions" / "lightgbm.parquet").exists():
        series["lightgbm"] = _test_predictions(res, "lightgbm")
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.6), sharex=True, sharey=True)
    out["ece"] = {}
    edges = np.linspace(0, 1, n_bins + 1)
    for ax, k in zip(axes, ks):
        ax.plot([0, 1], [0, 1], color=AXIS, lw=0.8, zorder=1)
        for name, d in series.items():
            s, y = d[f"s_{k}"].to_numpy(float), d[f"surv_{k}"].to_numpy(float)
            idx = np.clip(np.digitize(s, edges) - 1, 0, n_bins - 1)
            cnt = np.bincount(idx, minlength=n_bins)
            ok = cnt > 0
            mp = np.bincount(idx, weights=s, minlength=n_bins)[ok] / cnt[ok]
            mo = np.bincount(idx, weights=y, minlength=n_bins)[ok] / cnt[ok]
            ax.plot(mp, mo, color=MODEL_COLOR[name], marker="o", ms=3.2, markeredgecolor=SURFACE,
                    markeredgewidth=0.5, lw=1.3, label=MODEL_NAME[name])
            out["ece"].setdefault(name, {})[str(horizons[k])] = round(
                float(np.sum(cnt[ok] * np.abs(mp - mo)) / cnt.sum()), 4)
        ax.set_title(f"$t_k$ = {horizons[k]:,} turns".replace(",", "\u2009"))
        ax.set_xlabel("predicted survival")
        ax.set_aspect("equal")
    axes[0].set_ylabel("observed survival")
    h, lab = axes[0].get_legend_handles_labels()
    bottom_legend(fig, h[1:] if len(h) > len(series) else h, lab[1:] if len(lab) > len(series) else lab,
                  space=0.14)
    out["n_orbits"] = int(len(raw))
    return fig


def fig_da_parity(res: Results, out: dict):
    """Predicted against tracked angular DA at the label horizon (test split)."""
    a = pd.read_parquet(need(res.root / "aggregate" / "angular_da.parquet"))
    a = a[a.split == "test"]
    last = max(int(m.group(1)) for c in a.columns if (m := re.fullmatch(r"da_(\d+)", c)))
    col = f"da_{last}"
    tr = a[a.model == "tracked"].set_index(["pair_id", "angle_index"])[col]
    models = [m for m in ("survnet", "lightgbm", "fli_threshold", "knob", "knob_seed")
              if (a.model == m).any()]
    if tr.empty or not models:
        raise Skip("no test predictions")
    fig, axes = plt.subplots(1, len(models), figsize=(WIDTH, 1.75), sharex=True, sharey=True)
    lo, hi = float(tr.min()), float(tr.max())
    pad = 0.05 * (hi - lo)
    out["mae"] = {}
    for ax, m in zip(np.atleast_1d(axes), models):
        pr = a[a.model == m].set_index(["pair_id", "angle_index"])[col].reindex(tr.index)
        ok = np.isfinite(pr.to_numpy()) & np.isfinite(tr.to_numpy())
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=AXIS, lw=0.8, zorder=1)
        ax.scatter(tr.to_numpy()[ok], pr.to_numpy()[ok], s=1.6, color=MODEL_COLOR[m], alpha=0.35,
                   linewidths=0, rasterized=True)
        mae = float(np.mean(np.abs(pr.to_numpy()[ok] - tr.to_numpy()[ok])))
        out["mae"][m] = round(mae, 4)
        ax.set_title(MODEL_NAME[m], fontsize=8)
        ax.text(0.04, 0.96, f"MAE {mae:.3f}", transform=ax.transAxes, va="top", color=INK2, fontsize=7.5)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal")
        ax.set_xlabel("tracked DA")
    np.atleast_1d(axes)[0].set_ylabel("predicted DA")
    out["n_lines"] = int(len(tr))
    fig.tight_layout(w_pad=0.4)
    return fig


def fig_da_tune_maps(res: Results, out: dict):
    """Worst-seed DA of the held-out configurations over the tune plane: short tracking,
    tracking to the label horizon, and the survival network's prediction of the latter."""
    from matplotlib.colors import TwoSlopeNorm
    from scipy.stats import spearmanr

    p = res.pairs()
    pda = pd.read_parquet(need(res.root / "aggregate" / "pair_da.parquet"))
    last = max(int(m.group(1)) for c in pda.columns if (m := re.fullmatch(r"da_(\d+)", c)))
    held = p[p.split.isin(["test", "ood"])]
    feature_turns = res.transforms()["feature_turns"]
    short = {}
    for pid in held.pair_id:
        lab = res.npz("labels", pid)
        if lab is None:
            continue
        t = np.asarray(lab["da_turns"])
        short[pid] = float(np.asarray(lab["da_pair"])[np.argmin(np.abs(t - feature_turns))])
    if not short:
        raise Skip("no labels of held-out pairs")
    col = f"da_{last}"
    by_model = {m: pda[pda.model == m].set_index("pair_id")[col] for m in ("tracked", "survnet")}
    d = held[held.pair_id.isin(short)][["pair_id", "config_id", "family", "ood_family", "split", "qx", "qy"]]
    d = d.assign(short=d.pair_id.map(short), tracked=d.pair_id.map(by_model["tracked"]),
                 model=d.pair_id.map(by_model["survnet"])).dropna()
    # one point per configuration: the worst seed, as in E5 and E6
    cfg = d.groupby(["config_id", "ood_family"]).agg(
        family=("family", "first"), split=("split", "first"), qx=("qx", "first"), qy=("qy", "first"),
        short=("short", "min"), tracked=("tracked", "min"), model=("model", "min")).reset_index()
    e6 = res.root / "report" / "E6.json"
    target = (float(json.loads(e6.read_text())["records"][0]["threshold"]) if e6.exists()
              else float(cfg.tracked.quantile(0.25)))
    rows = [("Single maps (family A and A-like OOD)", cfg[cfg.family == "A"]),
            ("Chains (family B)", cfg[cfg.family == "B"])]
    rows = [(name, g) for name, g in rows if len(g)]
    panels = [("short", f"tracked to $10^{{{int(np.log10(feature_turns))}}}$ turns"),
              ("tracked", "tracked to the label horizon"),
              ("model", "predicted at the label horizon")]
    vmax = float(max(cfg[["short", "tracked", "model"]].max().max(), target * 1.5))
    norm = TwoSlopeNorm(vmin=0.0, vcenter=target, vmax=vmax)
    fig, axes = plt.subplots(len(rows), 3, figsize=(WIDTH, 2.25 * len(rows) + 0.5), sharex=True,
                             sharey=True, squeeze=False)
    out["target"] = round(target, 4)
    out["rows"] = {}
    for i, (name, g) in enumerate(rows):
        bad = g.tracked < target
        info = {"n_configs": int(len(g)), "n_below_target": int(bad.sum())}
        for j, (key, title) in enumerate(panels):
            ax = axes[i, j]
            for marker, sel in (("o", g.split == "test"), ("D", g.split == "ood")):
                sc = ax.scatter(g.qx[sel], g.qy[sel], c=g[key][sel], cmap=DIV, norm=norm, s=30,
                                marker=marker, edgecolors=SURFACE, linewidths=0.7, zorder=3)
            if key != "tracked":  # configurations on the wrong side of the target
                wrong = (g[key] < target) != bad
                ax.scatter(g.qx[wrong], g.qy[wrong], s=95, facecolors="none", edgecolors=INK,
                           linewidths=0.9, zorder=4)
                rho = float(spearmanr(g[key], g.tracked)[0])
                mae = float(np.mean(np.abs(g[key] - g.tracked)))
                ax.text(0.03, 0.04, f"rank corr. {rho:.2f}\nMAE {mae:.3f}", transform=ax.transAxes,
                        color=INK2, fontsize=7.5, va="bottom", zorder=6,
                        bbox=dict(facecolor=SURFACE, edgecolor="none", alpha=0.85, pad=1.5))
                info[key] = {"spearman": round(rho, 3), "mae": round(mae, 4),
                             "wrong_side": int(wrong.sum()),
                             "accepted_bad": int(((g[key] >= target) & bad).sum()),
                             "rejected_good": int(((g[key] < target) & ~bad).sum())}
            if i == 0:
                ax.set_title(title, fontsize=8.5)
            if i == len(rows) - 1:
                ax.set_xlabel("$Q_x$")
            if j == 0:
                ax.set_ylabel(f"{name}\n$Q_y$", fontsize=8)
            ax.set_aspect("equal")
        out["rows"][name] = info
    fig.tight_layout()
    cb = fig.colorbar(sc, ax=axes, fraction=0.03, pad=0.02)
    cb.set_label("worst-seed pair DA")
    cb.ax.axhline(target, color=INK, lw=0.9)
    cb.outline.set_visible(False)
    out["note"] = ("circles: test configurations, diamonds: out-of-distribution; rings: configurations "
                   "on the wrong side of the DA target; the other parameters of the configurations "
                   "(modulation amplitude, octupole, errors) vary from point to point")
    return fig


def fig_da_tune_scan(res: Results, out: dict, scan: Path | None = None):
    """Pair DA on a regular tune grid at several modulation amplitudes: tracked to the
    feature horizon, tracked to the label horizon, and predicted at the label horizon."""
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Rectangle
    from scipy.stats import spearmanr

    d, meta, target, qx, qy, ext = _scan(res, scan)
    eps_values = sorted(d.eps.unique())
    nf, nl = _turns(res)
    panels = [("da_short", f"tracked, ${nf}$ turns"),
              ("da_tracked", f"tracked, ${nl}$ turns"),
              ("da_predicted", f"predicted for ${nl}$ turns")]
    vmax = float(max(d[[k for k, _ in panels]].max().max(), target * 1.5))
    norm = TwoSlopeNorm(vmin=0.0, vcenter=target, vmax=vmax)
    cmap = DIV.copy()
    cmap.set_bad(GRID)
    n = len(eps_values)
    fig, axes = plt.subplots(n, 3, figsize=(WIDTH, 1.95 * n + 0.45), sharex=True, sharey=True,
                             squeeze=False)
    out.update(target=round(target, 4), n_pairs=int(len(d)), rows={})
    box = meta.get("heldout_box")
    for i, eps in enumerate(eps_values):
        g = d[d.eps == eps]
        bad = g.da_tracked < target
        info = {"n": int(len(g)), "n_below_target": int(bad.sum())}
        for j, (key, title) in enumerate(panels):
            ax = axes[i, j]
            grid = _scan_grid(g, key, qx, qy)
            im = ax.imshow(np.ma.masked_invalid(grid), origin="lower", extent=ext, cmap=cmap,
                           norm=norm, interpolation="nearest", aspect="equal")
            if np.isfinite(grid).sum() > 8 and np.nanmin(grid) < target < np.nanmax(grid):
                ax.contour(qx, qy, np.nan_to_num(grid, nan=target), levels=[target], colors=INK,
                           linewidths=0.7)
            ax.plot([ext[0], ext[1]], [ext[0], ext[1]], color=INK2, lw=0.6, ls=(0, (4, 3)))
            if box:
                ax.add_patch(Rectangle((box[0], box[0]), box[1] - box[0], box[1] - box[0],
                                       fill=False, edgecolor=INK2, lw=0.7))
            if key != "da_tracked" and len(g) > 2:
                rho = float(spearmanr(g[key], g.da_tracked)[0])
                mae = float(np.mean(np.abs(g[key] - g.da_tracked)))
                ax.set_title(f"rank corr. {rho:.2f}, MAE {mae:.3f}", loc="right", fontsize=6.5,
                             color=INK2, pad=2)
                info[key] = {"spearman": round(rho, 3), "mae": round(mae, 4),
                             "accepted_bad": int(((g[key] >= target) & bad).sum()),
                             "rejected_good": int(((g[key] < target) & ~bad).sum())}
            if i == 0:
                ax.text(0.0, 1.13, title, transform=ax.transAxes, fontsize=8.5, color=INK, va="bottom")
            if i == n - 1:
                ax.set_xlabel("$Q_x$")
            if j == 0:
                ax.set_ylabel(rf"$\varepsilon$ = {eps:g}" + "\n$Q_y$")
            ax.grid(False)
        out["rows"][f"eps={eps:g}"] = info
    fig.tight_layout()
    cb = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02)
    cb.set_label("pair DA")
    cb.ax.axhline(target, color=INK, lw=0.9)
    cb.outline.set_visible(False)
    out["note"] = ("one machine, one error realisation; black contour: DA target of E6; dashed: Qx = Qy; "
                   "square: tune box held out of the training; grey cells: no value")
    return fig


def _scan(res: Results, scan: Path | None):
    """Scan table, its metadata, the DA target and the sorted tune nodes."""
    if scan is None or not scan.exists():
        raise Skip("no tune scan (--tune-scan scan_da.parquet)")
    d = pd.read_parquet(scan)
    meta_file = scan.with_name("scan.json")
    meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
    e6 = res.root / "report" / "E6.json"
    target = (float(json.loads(e6.read_text())["records"][0]["threshold"]) if e6.exists()
              else float(d.da_tracked.quantile(0.25)))
    qx = np.array(meta.get("tunes_x") or np.sort(d.qx.unique()), float)
    qy = np.array(meta.get("tunes_y") or np.sort(d.qy.unique()), float)
    step = float(meta.get("tune_step") or (np.median(np.diff(qx)) if len(qx) > 1 else 0.01))
    ext = (qx[0] - step / 2, qx[-1] + step / 2, qy[0] - step / 2, qy[-1] + step / 2)
    return d, meta, target, qx, qy, ext


def _turns(res: Results):
    """Feature and label horizons as TeX powers of ten, e.g. ('10^{4}', '10^{6}')."""
    t = res.transforms()

    def tex(n):
        e = np.log10(n)
        return f"10^{{{int(round(e))}}}" if abs(e - round(e)) < 1e-9 else f"{n:,}"
    return tex(t["feature_turns"]), tex(t["label_turns"])


def _scan_series(res: Results, scan: Path, d) -> list:
    """Estimates compared with the DA tracked to the label horizon: (key, column, colour,
    label). The equal-cost tracking is there when the scan table has it."""
    nf, nl = _turns(res)
    info_file = scan.with_name("scan_da.json")
    info = json.loads(info_file.read_text()) if info_file.exists() else {}
    same = info.get("equiv_turns") == info.get("feature_turns")  # the prediction costs no extra tracking
    out = [("short", "da_short", ORANGE, f"tracked for ${nf}$ turns" + (" (equal cost)" if same else ""))]
    if "da_equiv" in d.columns and info.get("equiv_turns") and not same:
        mant, expo = f"{info['equiv_turns']:.1e}".split("e")
        out.append(("equiv", "da_equiv", AQUA,
                    f"tracked for ${mant}\\times10^{{{int(expo)}}}$ turns (equal cost)"))
    label = info.get("model_label")
    if "da_plain" in d.columns:
        out.append(("plain", "da_plain", MAGENTA, f"predicted for ${nl}$ turns, tracking data only"))
    out.append(("pred", "da_predicted", BLUE,
                f"predicted for ${nl}$ turns" + (f", {label}" if label else "")))
    return out


def _scan_short(series) -> list:
    """Column titles of the estimates: short enough to stand above a narrow map."""
    out = []
    for key, _col, _color, lab in series:
        if key in ("short", "equiv"):
            out.append(lab.replace("tracked for ", "tracked ").replace(" turns", "")
                       .replace(" (equal cost)", ""))
        elif key == "plain":
            out.append("pred., tracking only")
        else:
            out.append("pred., " + lab.split(", ", 1)[1] if ", " in lab else
                       lab.replace("predicted for ", "predicted ").replace(" turns", ""))
    return out


def _scan_grid(g, key, qx, qy):
    """Values of one amplitude on the (Qy, Qx) node grid; NaN where a point is missing."""
    grid = np.full((len(qy), len(qx)), np.nan)
    ix = np.abs(g.qx.to_numpy()[:, None] - qx[None, :]).argmin(axis=1)
    iy = np.abs(g.qy.to_numpy()[:, None] - qy[None, :]).argmin(axis=1)
    grid[iy, ix] = g[key].to_numpy(float) if isinstance(key, str) else key
    return grid


def _scan_decor(ax, ext, box):
    from matplotlib.patches import Rectangle

    ax.plot([ext[0], ext[1]], [ext[0], ext[1]], color=INK2, lw=0.6, ls=(0, (4, 3)))
    if box:
        ax.add_patch(Rectangle((box[0], box[0]), box[1] - box[0], box[1] - box[0], fill=False,
                               edgecolor=INK2, lw=0.7))
    ax.grid(False)


def fig_da_tune_scan_error(res: Results, out: dict, scan: Path | None = None):
    """Where the short tracking and the prediction differ from the tracked DA on the tune
    grid, and on which side of the DA target the prediction puts every point."""
    from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
    from matplotlib.patches import Patch

    d, meta, target, qx, qy, ext = _scan(res, scan)
    eps_values = sorted(d.eps.unique())
    series = _scan_series(res, scan, d)
    m = len(series)
    lim = float(np.nanquantile(np.abs(np.concatenate([d[c] - d.da_tracked for _, c, _, _ in series])),
                               0.98))
    lim = max(lim, 1e-3)
    norm = Normalize(vmin=0.0, vmax=lim)
    cmap = SEQ_RED.copy()
    cmap.set_bad(GRID)
    # classes of the prediction against the target: correct above, correct below, accepted bad, rejected good
    cls_colors = ["#cde2fb", "#f3c9c8", "#8f1f1f", "#eda100"]
    cls_names = ["above target, predicted above", "below target, predicted below",
                 "below target, predicted above (accepted)", "above target, predicted below (rejected)"]
    cls_cmap = ListedColormap(cls_colors)
    cls_cmap.set_bad(GRID)
    n = len(eps_values)
    row = 5.9 / (m + 1.35)
    height = row * n + 0.9
    fig = plt.figure(figsize=(WIDTH, height))
    gs = fig.add_gridspec(n, m + 3, width_ratios=[1] * m + [0.05, 0.3, 1], wspace=0.1, hspace=0.32,
                          left=0.1, right=0.98, top=1 - 0.45 / height, bottom=1.05 / height)
    axes = np.empty((n, m + 1), dtype=object)
    for i in range(n):
        for j, col in enumerate(list(range(m)) + [m + 2]):
            axes[i, j] = fig.add_subplot(gs[i, col], sharex=axes[0, 0] if i or j else None,
                                         sharey=axes[0, 0] if i or j else None)
            if j:
                axes[i, j].tick_params(labelleft=False)
            if i < n - 1:
                axes[i, j].tick_params(labelbottom=False)
    nf, nl = _turns(res)
    titles = _scan_short(series) + ["prediction against target"]
    out.update(target=round(target, 4), colour_range=round(lim, 4), rows={})
    box = meta.get("heldout_box")
    for i, eps in enumerate(eps_values):
        g = d[d.eps == eps]
        bad = (g.da_tracked < target).to_numpy()
        pbad = (g.da_predicted < target).to_numpy()
        cls = np.where(~bad & ~pbad, 0, np.where(bad & pbad, 1, np.where(bad & ~pbad, 2, 3)))
        info = {"n": int(len(g)), "n_below_target": int(bad.sum()),
                "accepted_bad": int((cls == 2).sum()), "rejected_good": int((cls == 3).sum())}
        for j, (key, col, _c, _l) in enumerate(series):
            e = g[col] - g.da_tracked
            im = axes[i, j].imshow(np.ma.masked_invalid(_scan_grid(g, e.abs().to_numpy(float), qx, qy)),
                                   origin="lower", extent=ext, cmap=cmap, norm=norm,
                                   interpolation="nearest", aspect="equal")
            axes[i, j].set_title(f"mean abs. {e.abs().mean():.3f}" if m < 4 else f"{e.abs().mean():.3f}",
                                 loc="right",
                                 fontsize=6.5, color=INK2, pad=2)
            info[key] = {"bias": round(float(e.mean()), 4), "mae": round(float(e.abs().mean()), 4),
                         "p95_abs": round(float(e.abs().quantile(0.95)), 4)}
        axes[i, m].imshow(np.ma.masked_invalid(_scan_grid(g, cls.astype(float), qx, qy)), origin="lower",
                          extent=ext, cmap=cls_cmap, norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], 4),
                          interpolation="nearest", aspect="equal")
        for j in range(m + 1):
            _scan_decor(axes[i, j], ext, box)
            if i == 0:
                axes[i, j].text(0.0, 1.13, titles[j], transform=axes[i, j].transAxes,
                                fontsize=8.5 if m < 3 else (7.5 if m < 4 else 6.8), color=INK, va="bottom")
            if i == n - 1:
                axes[i, j].set_xlabel("$Q_x$")
        axes[i, 0].set_ylabel(rf"$\varepsilon$ = {eps:g}" + "\n$Q_y$")
        out["rows"][f"eps={eps:g}"] = info
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[:, m]), extend="max", extendfrac=0.02)
    cb.set_label(f"absolute difference from the pair DA tracked for ${nl}$ turns", fontsize=7.5)
    cb.ax.tick_params(labelsize=6.5, pad=1)
    cb.outline.set_visible(False)
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(cls_colors, cls_names)],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), fontsize=7.5)
    out["note"] = "magnitude of the difference, sign dropped; colour range clipped at the 98th percentile"
    return fig


def fig_da_tune_scan_parity(res: Results, out: dict, scan: Path | None = None):
    """Short tracking and prediction against the tracked DA, one panel per amplitude."""
    from scipy.stats import spearmanr

    d, _meta, target, _qx, _qy, _ext = _scan(res, scan)
    eps_values = sorted(d.eps.unique())
    n = len(eps_values)
    ncol = min(n, 4)
    fig, axes = plt.subplots(1, ncol, figsize=(WIDTH, WIDTH / ncol + 0.75), sharex=True, sharey=True,
                             squeeze=False)
    hi = float(d[["da_short", "da_tracked", "da_predicted"]].max().max()) * 1.04
    nf, nl = _turns(res)
    series = _scan_series(res, scan, d)
    out["rows"] = {}
    for ax, eps in zip(axes.ravel(), eps_values):
        g = d[d.eps == eps]
        ax.plot([0, hi], [0, hi], color=AXIS, lw=0.8, zorder=1)
        ax.axvline(target, color=AXIS, lw=0.6)
        ax.axhline(target, color=AXIS, lw=0.6)
        for _key, col, color, _lab in series:
            ax.scatter(g.da_tracked, g[col], s=4, color=color, alpha=0.55, linewidths=0, rasterized=True)
        ax.set_title(rf"$\varepsilon$ = {eps:g}", fontsize=8.5)
        ax.set_xlabel("tracked DA")
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        ax.set_aspect("equal")
        out["rows"][f"eps={eps:g}"] = {
            k: {"spearman": round(float(spearmanr(g[c], g.da_tracked)[0]), 3) if len(g) > 2 else None,
                "mae": round(float((g[c] - g.da_tracked).abs().mean()), 4)}
            for k, c, _c, _l in series}
    axes[0, 0].set_ylabel("DA estimate")
    fig.suptitle(f"DA estimates against the DA tracked for ${nl}$ turns", fontsize=9, x=0.02,
                 ha="left")
    bottom_legend(fig, legend_handles({s[0]: s[2] for s in series}, {s[0]: s[3] for s in series},
                                      [s[0] for s in series]), ncol=min(len(series), 2) if len(series) > 3
                  else len(series), space=0.2 if len(series) < 4 else 0.3)
    return fig


def fig_da_tune_scan_relerr(res: Results, out: dict, scan: Path | None = None, clip=60.0):
    """Relative error of the short tracking and of the prediction against the tracked DA:
    against the tracked DA (top) and as distributions (bottom), one column per amplitude."""
    d, _meta, target, _qx, _qy, _ext = _scan(res, scan)
    d = d[d.da_tracked > 0]
    eps_values = sorted(d.eps.unique())
    nf, nl = _turns(res)
    series = _scan_series(res, scan, d)
    n = min(len(eps_values), 4)
    fig, axes = plt.subplots(2, n, figsize=(WIDTH, 4.3), sharey="row", squeeze=False,
                             gridspec_kw={"height_ratios": [1.25, 1], "hspace": 0.95})
    hi = float(d.da_tracked.max()) * 1.04
    bins = np.linspace(0, clip, 31)
    out.update(target=round(target, 4), clip_percent=clip, rows={})
    for j, eps in enumerate(eps_values[:n]):
        g = d[d.eps == eps]
        top, bot = axes[0, j], axes[1, j]
        top.axvline(target, color=AXIS, lw=0.6)
        info = {"n": int(len(g))}
        for k, (key, col, color, _name) in enumerate(series):
            rel = 100.0 * (g[col] - g.da_tracked) / g.da_tracked
            top.scatter(g.da_tracked, rel.abs().clip(0, clip), s=4, color=color, alpha=0.55,
                        linewidths=0, rasterized=True)
            bot.hist(rel.abs().clip(0, clip), bins=bins, color=color, histtype="step", linewidth=1.1)
            med, mabs = float(rel.median()), float(rel.abs().median())
            tag = _scan_short(series)[k]
            bot.text(0.0, 1.03 + 0.12 * (len(series) - 1 - k), f"{tag}: {mabs:.0f}%",
                     transform=bot.transAxes, fontsize=6.5, color=INK2, va="bottom", ha="left")
            info[key] = {"median_percent": round(med, 1), "median_abs_percent": round(mabs, 1),
                         "p90_abs_percent": round(float(rel.abs().quantile(0.9)), 1),
                         "n_clipped": int((rel.abs() > clip).sum())}
        top.set_title(rf"$\varepsilon$ = {eps:g}", fontsize=8.5)
        top.set_xlim(0, hi)
        top.set_ylim(0, clip)
        top.set_xlabel("tracked DA")
        bot.set_xlim(0, clip)
        bot.set_xlabel("abs. rel. error (%)")
        out["rows"][f"eps={eps:g}"] = info
    axes[0, 0].set_ylabel("abs. relative error (%)")
    fig.suptitle(f"Absolute relative error against the DA tracked for ${nl}$ turns", fontsize=9, x=0.02,
                 ha="left")
    axes[1, 0].set_ylabel("scan points")
    bottom_legend(fig, legend_handles({s[0]: s[2] for s in series}, {s[0]: s[3] for s in series},
                                      [s[0] for s in series]), ncol=min(len(series), 2) if len(series) > 3
                  else len(series), space=0.13 if len(series) < 4 else 0.17)
    out["note"] = (f"|estimate - tracked| / tracked; values beyond {clip:g}% drawn "
                   "at the edge; vertical line: DA target of E6; annotations: median and median absolute value")
    return fig


def fig_da_tune_scan_relerr_map(res: Results, out: dict, scan: Path | None = None, clip=50.0,
                                signed=False):
    """Relative error of the short tracking and of the prediction against the tracked DA,
    on the tune grid, one row per amplitude: its magnitude, or with its sign."""
    from matplotlib.colors import Normalize, TwoSlopeNorm

    d, meta, target, qx, qy, ext = _scan(res, scan)
    eps_values = sorted(d.eps.unique())
    nf, nl = _turns(res)
    norm = TwoSlopeNorm(vmin=-clip, vcenter=0.0, vmax=clip) if signed else Normalize(0.0, clip)
    cmap = (DIV if signed else SEQ_RED).copy()
    cmap.set_bad(GRID)
    n = len(eps_values)
    series = _scan_series(res, scan, d)
    m = len(series)
    wide = WIDTH * (0.82 if m < 3 else 1.0)
    height = wide * 0.74 / m * 1.11 * n + 0.45
    fig = plt.figure(figsize=(wide, height))
    gs = fig.add_gridspec(n, m + 1, width_ratios=[1] * m + [0.05], wspace=0.1, hspace=0.3, left=0.13,
                          right=0.88, top=1 - 0.45 / height, bottom=0.45 / height)
    axes = np.empty((n, m), dtype=object)
    for i in range(n):
        for j in range(m):
            axes[i, j] = fig.add_subplot(gs[i, j], sharex=axes[0, 0] if i or j else None,
                                         sharey=axes[0, 0] if i or j else None)
            if j:
                axes[i, j].tick_params(labelleft=False)
            if i < n - 1:
                axes[i, j].tick_params(labelbottom=False)
    titles = _scan_short(series)
    out.update(target=round(target, 4), clip_percent=clip, rows={})
    box = meta.get("heldout_box")
    for i, eps in enumerate(eps_values):
        g = d[d.eps == eps]
        ref = g.da_tracked.where(g.da_tracked > 0)
        info = {"n": int(len(g))}
        for j, (key, col, _c, _l) in enumerate(series):
            rel = 100.0 * (g[col] - ref) / ref
            shown = rel if signed else rel.abs()
            im = axes[i, j].imshow(np.ma.masked_invalid(_scan_grid(g, shown.to_numpy(float), qx, qy)),
                                   origin="lower", extent=ext, cmap=cmap, norm=norm,
                                   interpolation="nearest", aspect="equal")
            grid = _scan_grid(g, "da_tracked", qx, qy)
            if np.isfinite(grid).sum() > 8 and np.nanmin(grid) < target < np.nanmax(grid):
                axes[i, j].contour(qx, qy, np.nan_to_num(grid, nan=target), levels=[target],
                                   colors=INK, linewidths=0.6)
            axes[i, j].set_title(f"median {rel.median():+.0f}%" if signed
                                 else f"median abs. {rel.abs().median():.0f}%",
                                 loc="right", fontsize=6.5, color=INK2, pad=2)
            _scan_decor(axes[i, j], ext, box)
            if i == 0:
                axes[i, j].text(0.0, 1.13, titles[j], transform=axes[i, j].transAxes,
                                fontsize=8.5 if m < 4 else 7.2, color=INK, va="bottom")
            if i == n - 1:
                axes[i, j].set_xlabel("$Q_x$")
            info[key] = {"median_percent": round(float(rel.median()), 1),
                         "median_abs_percent": round(float(rel.abs().median()), 1),
                         "p90_abs_percent": round(float(rel.abs().quantile(0.9)), 1),
                         "n_clipped": int((rel.abs() > clip).sum())}
        axes[i, 0].set_ylabel(rf"$\varepsilon$ = {eps:g}" + "\n$Q_y$")
        out["rows"][f"eps={eps:g}"] = info
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[:, m]), extend="both" if signed else "max",
                      extendfrac=0.02)
    cb.set_label(("signed relative error" if signed else "absolute relative error")
                 + f" against the pair DA tracked for ${nl}$ turns (%)", fontsize=7.5)
    cb.ax.tick_params(labelsize=6.5, pad=1)
    cb.outline.set_visible(False)
    out["note"] = (("red: DA under-estimated, blue: over-estimated" if signed
                    else "magnitude of the relative error, sign dropped")
                   + f"; colours saturate at {clip:g}%; "
                   f"black contour: DA target of E6 on the DA tracked for the label horizon")
    return fig


def fig_da_tune_scan_relerr_signed(res: Results, out: dict, scan: Path | None = None):
    """The relative-error maps with their sign: where each estimate is too large or too small."""
    return fig_da_tune_scan_relerr_map(res, out, scan, signed=True)


# ---------------------------------------------------------------- indicator subsets
def _ablation(path: Path | None) -> dict:
    if path is None or not path.exists():
        raise Skip("no indicator-subset study (--ablation ablation.json)")
    return json.loads(path.read_text())


ABL_PANELS = [("study", "val", "tracking_study", "validation pairs"),
              ("study", "test", "tracking_study", "test pairs"),
              ("study", "ood", "tracking_study", "out-of-distribution pairs"),
              ("scan", "all", "tracking_scan", "tune scan")]


def fig_ablation_cost(res: Results, out: dict, ablation: Path | None = None, max_cost=6.0):
    """Error of the predicted pair DA of every indicator subset against its tracking cost,
    with the error of plain tracking of the same cost as a curve."""
    ab = _ablation(ablation)
    nf, nl = _turns(res)
    feature_turns = res.transforms()["feature_turns"]
    panels = [p for p in ABL_PANELS if p[2] in ab and all(r[p[0]].get(p[1]) for r in ab["subsets"])]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.4), sharex=True, squeeze=False)
    out.update(chosen=ab["chosen"], rule=ab["rule"], panels={})
    for ax, (kind, group, trk, title) in zip(axes.ravel(), panels):
        costs = sorted(float(c) for c in ab[trk] if float(c) <= max_cost)
        curve = [ab[trk][str(c)][group]["mae"] for c in costs]
        ax.plot(costs, curve, color=ORANGE, lw=1.6, zorder=2)
        info = {}
        for r in ab["subsets"]:
            m = r[kind][group]["mae"]
            chosen = r["name"] == ab["chosen"]
            ax.scatter([r["cost"]], [m], s=34 if chosen else 20, color=BLUE, zorder=3,
                       edgecolors=INK if chosen else SURFACE, linewidths=1.1 if chosen else 0.6)
            info[r["name"]] = {"cost": r["cost"], "mae": round(m, 4),
                               "tracking_mae": round(float(np.interp(r["cost"], costs, curve)), 4)}
        ax.set_title(title, fontsize=8.5, loc="left")
        ax.set_ylim(0, None)
        out["panels"][f"{kind}:{group}"] = info
    for ax in axes[-1]:
        ax.set_xlabel(f"cost (plain tracking for ${nf}$ turns = 1)")
    for ax in axes[:, 0]:
        ax.set_ylabel(f"MAE of the pair DA at ${nl}$ turns")
    top = axes[0, 0].secondary_xaxis("top", functions=(lambda c: c * feature_turns / 1e4,
                                                       lambda t: t * 1e4 / feature_turns))
    top.set_xlabel("equal-cost tracking length ($10^4$ turns)", fontsize=7.5)
    top.tick_params(labelsize=7)
    bottom_legend(fig, legend_handles({"a": ORANGE, "b": BLUE},
                                      {"a": "plain tracking of that cost",
                                       "b": "prediction from an indicator subset (ringed: chosen)"},
                                      ["a", "b"]), ncol=2, space=0.11)
    out["note"] = "a subset pays where its point lies below the curve"
    return fig


def fig_ablation_ranking(res: Results, out: dict, ablation: Path | None = None):
    """Every indicator subset, cheapest first: error of the prediction and of plain tracking
    of the same cost on the test pairs and on the tune scan, and bad points accepted."""
    ab = _ablation(ablation)
    recs = sorted(ab["subsets"], key=lambda r: (r["cost"], r["study"]["val"]["mae"]))
    has_scan = all(r["scan"].get("all") for r in recs) and "tracking_scan" in ab
    cols = [("study", "test", "tracking_study", "test pairs: MAE", "mae")]
    if has_scan:
        cols += [("scan", "all", "tracking_scan", "tune scan: MAE", "mae"),
                 ("scan", "all", "tracking_scan", "tune scan: bad points accepted", "accepted_bad")]
    y = np.arange(len(recs))[::-1]
    fig, axes = plt.subplots(1, len(cols), figsize=(WIDTH, 0.3 * len(recs) + 1.3), sharey=True,
                             squeeze=False)
    out.update(chosen=ab["chosen"], rows={})
    for ax, (kind, group, trk, title, key) in zip(axes.ravel(), cols):
        costs = sorted(float(c) for c in ab[trk])
        curve = [ab[trk][str(c)][group][key] for c in costs]
        pred = [r[kind][group][key] for r in recs]
        trkv = [float(np.interp(r["cost"], costs, curve)) for r in recs]
        ax.barh(y + 0.19, trkv, height=0.34, color=ORANGE)
        ax.barh(y - 0.19, pred, height=0.34, color=BLUE)
        ax.set_title(title, fontsize=8.5, loc="left")
        ax.grid(axis="y", visible=False)
        for r, p, tv in zip(recs, pred, trkv):
            out["rows"].setdefault(r["name"], {"cost": r["cost"]})[f"{kind}:{group}:{key}"] = {
                "prediction": round(float(p), 4), "tracking": round(tv, 4)}
    axes[0, 0].set_yticks(y)
    axes[0, 0].set_yticklabels([f"{r['name']}  ({r['cost']:.2f})" + ("  *" if r["name"] == ab["chosen"] else "")
                                for r in recs], fontsize=7.5)
    bottom_legend(fig, legend_handles({"a": ORANGE, "b": BLUE},
                                      {"a": "plain tracking of equal cost", "b": "prediction"},
                                      ["a", "b"], marker="s"), ncol=2, space=0.16)
    out["note"] = "subsets sorted by cost (in brackets, plain tracking to the feature horizon = 1); * chosen"
    return fig


def fig_ablation_scan_eps(res: Results, out: dict, ablation: Path | None = None):
    """Tune scan, per modulation amplitude: error of every subset against its cost, with
    the error of plain tracking of the same cost."""
    ab = _ablation(ablation)
    if "tracking_scan" not in ab:
        raise Skip("the indicator-subset study has no tune scan")
    nf, nl = _turns(res)
    keys = [k for k in ab["tracking_scan"][next(iter(ab["tracking_scan"]))] if k != "all"]
    keys.sort(key=lambda k: float(k.split("=")[1]))
    n = len(keys)
    fig, axes = plt.subplots(1, n, figsize=(WIDTH, WIDTH / n + 0.95), sharex=True, sharey=True,
                             squeeze=False)
    out.update(chosen=ab["chosen"], panels={})
    for ax, key in zip(axes.ravel(), keys):
        costs = sorted(float(c) for c in ab["tracking_scan"] if float(c) <= 6.0)
        ax.plot(costs, [ab["tracking_scan"][str(c)][key]["mae"] for c in costs], color=ORANGE, lw=1.6)
        for r in ab["subsets"]:
            chosen = r["name"] == ab["chosen"]
            ax.scatter([r["cost"]], [r["scan"][key]["mae"]], s=30 if chosen else 16, color=BLUE, zorder=3,
                       edgecolors=INK if chosen else SURFACE, linewidths=1.0 if chosen else 0.5)
        ax.set_title(rf"$\varepsilon$ = {float(key.split('=')[1]):g}", fontsize=8.5)
        ax.set_xlabel("cost")
        out["panels"][key] = {r["name"]: round(r["scan"][key]["mae"], 4) for r in ab["subsets"]}
    top = max(max(ab["tracking_scan"]["1.0"][k]["mae"] for k in keys),
              max(r["scan"][k]["mae"] for r in ab["subsets"] for k in keys))
    axes[0, 0].set_ylim(0, 1.06 * top)
    axes[0, 0].set_ylabel(f"MAE of the pair DA at ${nl}$ turns")
    bottom_legend(fig, legend_handles({"a": ORANGE, "b": BLUE},
                                      {"a": "plain tracking of that cost",
                                       "b": "prediction from an indicator subset (ringed: chosen)"},
                                      ["a", "b"]), ncol=2, space=0.22)
    out["note"] = f"cost in units of plain tracking for the feature horizon"
    return fig


# ---------------------------------------------------------------- read-out of the DA
READOUT_NAME = {"product": "product of probabilities", "runmin": "running minimum", "thr0.5": "cut at 0.5",
                "expect": "expected edge", "median": "median edge", "mode": "most likely edge"}
VARIANT_NAME = {"product": "NLL + DA (product)", "nll": "NLL only", "runmin": "NLL + DA (running min.)",
                "da-only": "DA only", "edge": "edge position"}


def fig_readout_compare(res: Results, out: dict, readout: Path | None = None):
    """Every training variant and read-out of the DA: error of the pair DA on the study's
    pairs and on the tune scan (with the scatter between the members of the ensemble),
    and the mean signed difference."""
    if readout is None or not readout.exists():
        raise Skip("no read-out study (--readout readout.json)")
    rd = json.loads(readout.read_text())
    rows = rd["rows"]
    has_scan = all(r["scan"].get("all") for r in rows)
    nf, nl = _turns(res)
    panels = [("study", "val", "validation: MAE", "mae"), ("study", "test", "test: MAE", "mae")]
    if has_scan:
        panels += [("scan", "all", "tune scan: MAE", "mae"), ("scan", "all", "tune scan: bias", "bias")]
    y = np.arange(len(rows))[::-1]
    fig, axes = plt.subplots(1, len(panels), figsize=(WIDTH, 0.27 * len(rows) + 1.0), sharey=True,
                             squeeze=False)
    out.update(chosen=rd["chosen"], rule=rd["rule"], rows={})
    for ax, (kind, group, title, key) in zip(axes.ravel(), panels):
        vals = [r[kind][group][key] for r in rows]
        cap = 2.6 * float(np.median(np.abs(vals)))  # the worst combinations run off the axis
        if key == "mae":
            ax.barh(y, vals, height=0.62, color=BLUE)
            ax.set_xlim(0, cap)
            for yy, v in zip(y, vals):
                if v > cap:
                    ax.text(cap * 0.97, yy, f"{v:.3f}", ha="right", va="center", fontsize=6.3, color="white")
            ax.errorbar([r[kind][group]["member_mae_mean"] for r in rows], y,
                        xerr=[r[kind][group]["member_mae_std"] for r in rows], fmt="o", color=INK,
                        markersize=2.5, lw=0.9, capsize=1.5)
        else:
            ax.barh(y, vals, height=0.62, color=MUTED)
            ax.axvline(0, color=AXIS, lw=0.8)
            lim = 2.6 * float(np.median(np.abs(vals)))
            ax.set_xlim(-lim, lim)
        ax.set_title(title, fontsize=8, loc="left")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="x", labelsize=7)
        ax.locator_params(axis="x", nbins=3)
        for r, v in zip(rows, vals):
            out["rows"].setdefault(f"{r['variant']}/{r['readout']}", {})[f"{kind}:{group}:{key}"] = round(float(v), 4)
    axes[0, 0].set_yticks(y)
    axes[0, 0].set_yticklabels(
        [f"{VARIANT_NAME.get(r['variant'], r['variant'])} / {READOUT_NAME.get(r['readout'], r['readout'])}"
         + ("  *" if (r["variant"], r["readout"]) == (rd["chosen"]["variant"], rd["chosen"]["readout"]) else "")
         + ("  [used]" if rd.get("adopted") and (r["variant"], r["readout"]) == (
             rd["adopted"]["variant"], rd["adopted"]["readout"]) else "")
         for r in rows], fontsize=7)
    out["note"] = ("training / read-out, best validation error first; bars: ensemble; dots with bars: mean and "
                   f"scatter of the members alone; DA at ${nl}$ turns; * chosen")
    fig.tight_layout()
    return fig


def _fits(res: Results) -> pd.DataFrame:
    return pd.read_parquet(need(res.root / "timehead" / "fits.parquet"))


def fig_timehead_curves(res: Results, out: dict, n_show=4):
    """Time-head posterior bands against the tracked DA of pairs with long labels."""
    fits = _fits(res)
    cand = [pid for pid in fits.pair_id.unique() if pid in res.have("long")]
    if not cand:
        raise Skip("no fitted pair with long labels")
    cand = sorted(cand, key=lambda x: (x not in res.have("gold"), x))[:n_show]
    tcols = sorted((c for c in fits.columns if c.startswith("target_turn_")),
                   key=lambda c: int(c.rsplit("_", 1)[1]))
    ncol = 2 if len(cand) > 2 else len(cand)
    nrow = -(-len(cand) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(WIDTH, 2.3 * nrow), sharex=True, squeeze=False)
    for ax in axes.ravel()[len(cand):]:
        ax.set_visible(False)
    styles = {("model2", "model"): (BLUE, "Model 2, predicted DA"),
              ("model4", "model"): (ORANGE, "Model 4, predicted DA"),
              ("model2", "comparator"): (AQUA, "Model 2, tracked DA"),
              ("model4", "comparator"): (YELLOW, "Model 4, tracked DA")}
    for n_ax, (ax, pid) in enumerate(zip(axes.ravel(), cand)):
        t, da, _ = res.da_curve(pid)
        ax.plot(np.log10(t), da, color=INK, lw=1.2, label="tracked", zorder=4)
        for (dm, meth), (color, label) in styles.items():
            row = fits[(fits.pair_id == pid) & (fits.da_model == dm) & (fits.method == meth)]
            if row.empty:
                continue
            row = row.iloc[0]
            tt = np.log10([row[c] for c in tcols])
            j = [int(c.rsplit("_", 1)[1]) for c in tcols]
            ax.fill_between(tt, [row[f"da_q05_{i}"] for i in j], [row[f"da_q95_{i}"] for i in j],
                            color=color, alpha=0.12, lw=0)
            ax.plot(tt, [row[f"da_q50_{i}"] for i in j], color=color, marker="o", ms=3, lw=1.2,
                    markeredgecolor=SURFACE, markeredgewidth=0.5, label=label)
        ax.set_title(pid)
        if n_ax // ncol == nrow - 1:
            ax.set_xlabel("turns $N$")
        if n_ax % ncol == 0:
            ax.set_ylabel("pair DA")
        log_turn_ticks(ax, lo=3, hi=9)
    h, lab = axes[0, 0].get_legend_handles_labels()
    bottom_legend(fig, h, lab, space=0.12)
    out["pairs"] = cand
    return fig


def fig_rho_kappa(res: Results, out: dict):
    """Posterior medians of rho* and kappa against the modulation amplitude."""
    fits = _fits(res)
    fits = fits[fits.method == "model"].merge(res.pairs()[["pair_id", "eps", "fam"]], on="pair_id")
    if fits.empty:
        raise Skip("no model fits")
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.2), sharex=True)
    fams = [f for f in FAMILY_COLOR if (fits.fam == f).any()]
    for j, dm in enumerate(("model2", "model4")):
        d = fits[fits.da_model == dm]
        for i, (col, name) in enumerate((("rho_median", r"$\rho_*$"), ("kappa_median", r"$\kappa$"))):
            ax = axes[i, j]
            for f in fams:
                s = d[d.fam == f]
                ax.scatter(s.eps, s[col], s=8, color=FAMILY_COLOR[f], edgecolors=SURFACE, linewidths=0.3)
            ax.set_xscale("symlog", linthresh=1.0)
            ax.set_xticks([0, 1, 10, 100])
            ax.set_xticklabels(["0", "1", "10", "100"])
            ax.set_title(f"{name}, Model {dm[-1]}")
            if i == 0:  # rho* spans orders of magnitude when a fit runs away
                ax.set_yscale("log")
            if i == 1:
                ax.set_xlabel(r"modulation amplitude $\varepsilon$")
    bottom_legend(fig, legend_handles(FAMILY_COLOR, FAMILY_NAME, fams), space=0.1)
    out["n_fits"] = int(len(fits))
    return fig


def fig_generation_progress(res: Results, out: dict):
    """Files present per generation stage against the number the design asks for."""
    p = res.pairs()
    n = len(p)
    stages = [("coarse", "npz", n), ("orbits", "parquet", n), ("labels", "npz", n),
              ("replicas", "npz", n), ("long", "npz", int(p["long"].sum())),
              ("gold", "npz", int(p["gold"].sum()))]
    done = [len(res.have(s, ext)) for s, ext, _ in stages]
    total = [t for _, _, t in stages]
    frac = [d / t if t else 0 for d, t in zip(done, total)]
    fig, ax = plt.subplots(figsize=(WIDTH * 0.72, 2.3))
    y = np.arange(len(stages))[::-1]
    ax.barh(y, [1] * len(stages), height=0.5, color=GRID)
    ax.barh(y, frac, height=0.5, color=BLUE)
    for yi, d, t, f in zip(y, done, total, frac):
        ax.text(1.02, yi, f"{d:,} / {t:,}".replace(",", " "), va="center", color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels([s for s, _, _ in stages])
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "25 %", "50 %", "75 %", "100 %"])
    ax.set_xlabel("pairs done")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    out["done"] = {s: d for (s, _, _), d in zip(stages, done)}
    out["total"] = {s: t for (s, _, t) in stages}
    fig.tight_layout()
    return fig


def fig_loss_times(res: Results, out: dict):
    """Fraction of band orbits still alive against turns, per family (all splits)."""
    t = res.targets()
    p = res.pairs()[["pair_id", "fam"]]
    d = t[["pair_id", "lost_turn"]].merge(p, on="pair_id")
    grid = np.logspace(2, 6, 81)
    fig, ax = plt.subplots(figsize=(WIDTH * 0.72, 2.8))
    fams = [f for f in FAMILY_COLOR if (d.fam == f).any()]
    out["alive_at_label_horizon"] = {}
    for f in fams:
        lt = d.lost_turn[d.fam == f].to_numpy(float)
        lt = np.where(lt < 0, np.inf, lt)
        alive = [(lt >= g).mean() for g in grid]
        ax.plot(np.log10(grid), alive, color=FAMILY_COLOR[f], label=FAMILY_NAME[f])
        out["alive_at_label_horizon"][f] = round(float(np.isinf(lt).mean()), 4)
    feature_turns = res.transforms()["feature_turns"]
    ax.axvline(np.log10(feature_turns), color=AXIS, lw=0.8)
    ax.text(np.log10(feature_turns) + 0.04, 0.03, "feature horizon", color=MUTED, fontsize=7.5,
            transform=ax.get_xaxis_transform())
    ax.set_xlabel("turns $N$")
    ax.set_ylabel("fraction of band orbits alive")
    log_turn_ticks(ax, lo=2, hi=6)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", bbox_to_anchor=(1.62, 1.0))
    out["n_orbits"] = int(len(d))
    return fig


def fig_training_curves(res: Results, out: dict):
    """Training and validation loss of every member of the survival-network ensemble."""
    log = need(res.root / "logs" / "train" / "survnet.log")
    pat = re.compile(r"member (\d+)/\d+: epoch (\d+)/\d+ train ([\d.]+) val ([\d.]+)")
    rows = [(int(m[1]), int(m[2]), float(m[3]), float(m[4])) for line in log.read_text().splitlines()
            if (m := pat.search(line))]
    if not rows:
        raise Skip("no epoch lines in the survival-network log")
    d = pd.DataFrame(rows, columns=["member", "epoch", "train", "val"])
    fig, ax = plt.subplots(figsize=(WIDTH * 0.72, 2.7))
    for k, g in d.groupby("member"):
        ax.plot(g.epoch, g.train, color=BLUE, lw=1.0, alpha=0.8, label="training" if k == 1 else None)
        ax.plot(g.epoch, g.val, color=ORANGE, lw=1.0, alpha=0.8, label="validation" if k == 1 else None)
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss (negative log-likelihood)")
    ax.legend(loc="upper right")
    best = d.loc[d.groupby("member").val.idxmin()]
    out.update(members=int(d.member.nunique()), epochs=int(d.epoch.max()),
               best_val={int(r.member): round(float(r.val), 4) for r in best.itertuples()},
               best_epoch={int(r.member): int(r.epoch) for r in best.itertuples()},
               final_train=round(float(d[d.epoch == d.epoch.max()].train.mean()), 4),
               final_val=round(float(d[d.epoch == d.epoch.max()].val.mean()), 4))
    fig.tight_layout()
    return fig


def fig_metric_summary(res: Results, out: dict):
    """E1 (integrated Brier score) and E2 (concordance) per model and group."""
    tables = {}
    for key, col in (("E1", "ibs"), ("E2", "c_td")):
        f = res.root / "report" / f"{key}.json"
        if f.exists():
            tables[key] = (pd.DataFrame(json.loads(f.read_text())["records"]), col)
    if not tables:
        raise Skip("no E1/E2 experiment files")
    fig, axes = plt.subplots(1, len(tables), figsize=(WIDTH, 2.6))
    titles = {"E1": "E1: integrated Brier score (lower is better)",
              "E2": "E2: time-dependent concordance (higher is better)"}
    models = ["fli_threshold", "lightgbm", "survnet"]
    for ax, (key, (d, col)) in zip(np.atleast_1d(axes), tables.items()):
        groups = [g for g in GROUPS if (d.group == g).any()]
        for m in models:
            s = d[d.model == m].set_index("group").reindex(groups)
            ax.plot(range(len(groups)), s[col], color=MODEL_COLOR[m], marker="o", ms=6,
                    markeredgecolor=SURFACE, markeredgewidth=0.9, ls="", label=MODEL_NAME[m])
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([GROUP_NAME[g] for g in groups], rotation=25, ha="right")
        ax.set_title(titles[key], fontsize=8.5)
        ax.grid(axis="x", visible=False)
        out[key] = {m: {g: round(float(v), 4) for g, v in
                        d[d.model == m].set_index("group")[col].items()} for m in d.model.unique()}
    h, lab = np.atleast_1d(axes)[0].get_legend_handles_labels()
    bottom_legend(fig, h, lab, space=0.1)
    return fig


def fig_throughput(res: Results, out: dict, bench: Path | None = None):
    """Stage 0 throughput of plain tracking against the particles per process."""
    f = bench if bench and bench.exists() else res.root / "bench.json"
    b = json.loads(need(f).read_text())
    d = pd.DataFrame(b["rows"])
    d = d[d["mode"] == "plain"]
    fig, ax = plt.subplots(figsize=(WIDTH * 0.72, 2.7))
    procs = sorted(d.processes.unique())
    shades = [SEQ(x) for x in np.linspace(0.25, 1.0, len(procs))]
    for pr, color in zip(procs, shades):
        s = d[d.processes == pr].sort_values("n_particles")
        ax.plot(s.n_particles, s.orbit_turns_per_s, color=color, marker="o", ms=4.5,
                markeredgecolor=SURFACE, markeredgewidth=0.6, label=f"{pr} process" + ("es" if pr > 1 else ""))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("particles per process")
    ax.set_ylabel("orbit-turns per second (all processes)")
    ax.legend(title=f"context: {b.get('context', '?')}", loc="lower right")
    out["best_plain"] = b["best"]["plain"]
    fig.tight_layout()
    return fig


FIGURES = {
    "generation-progress": fig_generation_progress,
    "stability-maps": fig_stability_maps,
    "edge-vs-eps": fig_edge_vs_eps,
    "da-curves": fig_da_curves,
    "loss-times": fig_loss_times,
    "indicator-separation": fig_indicator_separation,
    "feature-importance": fig_feature_importance,
    "training-curves": fig_training_curves,
    "reliability": fig_reliability,
    "da-parity": fig_da_parity,
    "metric-summary": fig_metric_summary,
    "da-tune-maps": fig_da_tune_maps,
    "da-tune-scan": fig_da_tune_scan,
    "da-tune-scan-error": fig_da_tune_scan_error,
    "da-tune-scan-parity": fig_da_tune_scan_parity,
    "da-tune-scan-relerr": fig_da_tune_scan_relerr,
    "da-tune-scan-relerr-map": fig_da_tune_scan_relerr_map,
    "da-tune-scan-relerr-signed": fig_da_tune_scan_relerr_signed,
    "ablation-cost": fig_ablation_cost,
    "ablation-ranking": fig_ablation_ranking,
    "ablation-scan-eps": fig_ablation_scan_eps,
    "readout-compare": fig_readout_compare,
    "timehead-curves": fig_timehead_curves,
    "rho-kappa": fig_rho_kappa,
    "throughput": fig_throughput,
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("results", type=Path, help="results/<preset> directory (may be incomplete)")
    ap.add_argument("iteration", type=Path, help="report/iterations/<name> directory")
    ap.add_argument("--bench", type=Path, help="bench.json of Stage 0")
    ap.add_argument("--tune-scan", type=Path, help="scan_da.parquet of workflow/tune_scan.py")
    ap.add_argument("--ablation", type=Path, help="ablation.json of workflow/feature_ablation.py")
    ap.add_argument("--readout", type=Path, help="readout.json of workflow/readout_study.py")
    ap.add_argument("--only", nargs="+", choices=sorted(FIGURES), help="draw these figures only")
    ap.add_argument("--png", action="store_true", help="also write PNG copies (for a quick look)")
    args = ap.parse_args(argv)
    if not args.results.is_dir():
        sys.exit(f"no results directory {args.results}")
    out_dir = args.iteration / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_file = out_dir / "figures.json"
    meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
    res = Results(args.results)
    for name in args.only or FIGURES:
        info = {}
        try:
            extra = {"throughput": args.bench, "da-tune-scan": args.tune_scan,
                     "da-tune-scan-error": args.tune_scan, "da-tune-scan-parity": args.tune_scan,
                     "da-tune-scan-relerr": args.tune_scan,
                     "da-tune-scan-relerr-map": args.tune_scan,
                     "da-tune-scan-relerr-signed": args.tune_scan,
                     "ablation-cost": args.ablation, "ablation-ranking": args.ablation,
                     "ablation-scan-eps": args.ablation, "readout-compare": args.readout}
            fig = (FIGURES[name](res, info, extra[name]) if name in extra
                   else FIGURES[name](res, info))
        except Skip as exc:
            print(f"skipped {name}: {exc}")
            meta.pop(name, None)
            continue
        fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
        if args.png:
            fig.savefig(out_dir / f"{name}.png", bbox_inches="tight", dpi=130)
        plt.close(fig)
        meta[name] = info
        print(f"wrote {name}")
    meta_file.write_text(json.dumps(meta, indent=1, sort_keys=True, default=str) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
