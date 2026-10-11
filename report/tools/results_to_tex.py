#!/usr/bin/env python3
"""Turn a results directory of the study into LaTeX inputs for one report iteration.

    python report/tools/results_to_tex.py results/<preset> report/iterations/<name> \
        [--bench results/stage0/bench.json] [--init]

Reads (whatever exists) from ``results/<preset>/``: ``config.resolved.yaml``,
``modulation.json``, ``pairs.parquet``, ``generation_summary.json``,
``dataset/targets.parquet`` and ``transforms.json``,
``aggregate/calibration.json``, ``report/metrics.json``, ``progress/*/*.json``
and ``bench.json``; writes ``<iteration>/results/``:

* ``auto-macros.tex`` -- \\renewcommand of the iteration metadata (preset,
  config hash, commits, context, run dates, wall time) and of every
  preset-dependent number used by the template (``\\cfg...`` macros);
* one table body per file: ``pairs``, ``dataset``, ``generation``,
  ``calibration``, ``bench``, ``compute``, ``E1``..``E7``, ``gonogo``.

Only the standard library and PyYAML are required; pandas/pyarrow (present in
the study environment) are used for the Parquet-based tables when available.
``--init`` first creates the iteration folder from ``iterations/_skeleton``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import shutil
import sys
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1]

MODEL_NAMES = {
    "fli_threshold": "FLI threshold", "lightgbm": "LightGBM", "knob": "Knob regressor",
    "knob_seed": "Knob regressor + seed", "survnet_raw": "Survival net (raw)",
    "survnet": "Survival net", "tracked": "Tracked",
}
GROUPS = ["test", "ood:tune_box", "ood:strong_mod", "ood:fresh_seeds", "ood:new_element"]
GROUP_NAMES = {"test": "Test", "ood:tune_box": "Tune box", "ood:strong_mod": "Strong mod.",
               "ood:fresh_seeds": "Fresh seeds", "ood:new_element": "New element"}


# ---------------------------------------------------------------- formatting
_TEX = {"\\": r"\textbackslash{}", "_": r"\_", "%": r"\%", "&": r"\&", "#": r"\#",
        "$": r"\$", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\^{}"}


def short_commit(c: str) -> str:
    """Abbreviate a commit hash to 12 characters, keeping a '+dirty' suffix."""
    head, sep, tail = c.partition("+")
    return head[:12] + sep + tail


def tex_escape(s) -> str:
    return "".join(_TEX.get(ch, ch) for ch in str(s))


def num(v, digits=3) -> str:
    """Number for a table cell: 3 significant digits, -- for missing, infinity."""
    if v is None:
        return "--"
    if isinstance(v, str):
        return tex_escape(v)
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return rf"\num{{{v}}}"
    if math.isnan(v):
        return "--"
    if math.isinf(v):
        return r"$\infty$" if v > 0 else r"$-\infty$"
    if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
        return rf"\num{{{v:.{digits - 1}e}}}"
    return rf"\num{{{float(f'{v:.{digits}g}')}}}"


def turns(n) -> str:
    """Turn count as a power of ten when possible (for running text)."""
    n = int(n)
    if n <= 0:
        return rf"\num{{{n}}}"
    k = round(math.log10(n))
    for mant in range(1, 10):
        if mant * 10**k == n or mant * 10 ** (k - 1) == n:
            e = k if mant * 10**k == n else k - 1
            return (rf"\ensuremath{{10^{{{e}}}}}" if mant == 1
                    else rf"\ensuremath{{{mant}\times10^{{{e}}}}}")
    return rf"\num{{{n}}}"


def pretty(text) -> str:
    """Escape a plain-text verdict string and typeset its ASCII operators."""
    t = tex_escape(str(text))
    t = re.sub(r"\bmodel(\d)\b", r"Model~\1", t)
    for a, b in (("<=", r"$\le$"), (">=", r"$\ge$"), ("+-", r"$\pm$"),
                 (" > ", r" $>$ "), (" < ", r" $<$ ")):
        t = t.replace(a, b)
    return re.sub(r"(?<=[\d)]) x (?=[\w(])", lambda _: r" $\times$ ", t)


def tabular(header: list[str], rows: list[list[str]], align: str | None = None) -> str:
    align = align or ("l" + "r" * (len(header) - 1))
    lines = [r"\begin{adjustbox}{max width=\linewidth}", rf"\begin{{tabular}}{{@{{}}{align}@{{}}}}",
             r"\toprule", " & ".join(header) + r"\\", r"\midrule"]
    lines += [" & ".join(r) + r"\\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}"]
    return "\n".join(lines) + "\n"


def pivot(records, row_key, col_key, value, cols=GROUPS, row_names=MODEL_NAMES, fmt=num):
    rows_order = []
    cell = {}
    for r in records:
        rk = r[row_key] if isinstance(row_key, str) else tuple(r[k] for k in row_key)
        if rk not in rows_order:
            rows_order.append(rk)
        cell[(rk, r[col_key])] = r.get(value)
    present = [c for c in cols if any((rk, c) in cell for rk in rows_order)]
    out = []
    for rk in rows_order:
        if row_names is None:
            label = rk  # already LaTeX
        elif isinstance(rk, str):
            label = row_names.get(rk, tex_escape(rk))
        else:
            label = " / ".join(tex_escape(x) for x in rk)
        out.append([label] + [fmt(cell.get((rk, c))) for c in present])
    return present, out


# ---------------------------------------------------------------- readers
def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def read_parquet(path):
    try:
        import pandas as pd

        return pd.read_parquet(path)
    except Exception:
        return None


# ---------------------------------------------------------------- macros
def macro(name, value) -> str:
    return rf"\renewcommand{{\{name}}}{{{value}}}"


def config_macros(cfg: dict, res: Path) -> list[str]:
    s, m, f, o, g, t = (cfg["space"], cfg["modulation"], cfg["families"], cfg["ood"],
                        cfg["grid"], cfg["tracking"])
    rp, lg, gd, tr, th, ev = (cfg["replicas"], cfg["long"], cfg["gold"], cfg["train"],
                              cfg["timehead"], cfg["evaluate"])
    oc = sorted(set(o["n_configs"].values()))
    per_angle = g["band_n_radii"] + g["deep_n_radii"]
    sp = cfg["split"]
    out = {
        "cfgGlobalSeed": cfg["global_seed"],
        "cfgTuneLo": s["tune_range"][0], "cfgTuneHi": s["tune_range"][1],
        "cfgBoxLo": s["heldout_box"][0], "cfgBoxHi": s["heldout_box"][1],
        "cfgSextupole": s["sextupole"],
        "cfgOctLo": s["octupole_mu_range"][0], "cfgOctHi": s["octupole_mu_range"][1],
        "cfgElementsB": ", ".join(str(x) for x in s["n_elements_b"]),
        "cfgErrorSigma": s["error_sigma_rel"],
        "cfgEpsPZero": m["eps_p_zero"],
        "cfgEpsLogLo": f"{m['eps_log2_range'][0]:g}", "cfgEpsLogHi": f"{m['eps_log2_range'][1]:g}",
        "cfgNConfigsA": f["n_configs_a"], "cfgNConfigsB": f["n_configs_b"],
        "cfgSeeds": f["seeds_per_config"],
        "cfgOODConfigs": "/".join(str(x) for x in oc), "cfgOODSeeds": o["seeds_per_config"],
        "cfgStrongLogLo": f"{o['strong_mod_log2_range'][0]:g}",
        "cfgStrongLogHi": f"{o['strong_mod_log2_range'][1]:g}",
        "cfgBBdQLo": o["bb_tune_shift_range"][0], "cfgBBdQHi": o["bb_tune_shift_range"][1],
        "cfgBBdLo": o["bb_separation_range"][0], "cfgBBdHi": o["bb_separation_range"][1],
        "cfgBBOrder": o["bb_max_order"],
        "cfgSplit": "/".join(f"{round(100 * sp[k])}" for k in ("train", "val", "cal", "test")),
        "cfgNAngles": g["n_angles"], "cfgCoarseRadii": g["coarse_n_radii"],
        "cfgCoarseRmax": g["coarse_r_max"], "cfgBandRadii": g["band_n_radii"],
        "cfgDeepRadii": g["deep_n_radii"], "cfgOrbitsPerAngle": per_angle,
        "cfgOrbitsPerPair": per_angle * g["n_angles"], "cfgLossRadius": f"{g['loss_radius']:g}",
        "cfgCoarseTurns": turns(t["coarse_turns"]), "cfgFeatureTurns": turns(t["feature_turns"]),
        "cfgLabelTurns": turns(t["label_turns"]),
        "cfgLabelChunk": turns(t["label_turns"] // t["label_chunks"]),
        "cfgSampleTurns": ", ".join(turns(x) for x in t["sample_turns"]),
        "cfgRemTurns": ", ".join(turns(x) for x in t["rem_turns"]),
        "cfgFmaWindow": rf"\num{{{t['fma_window']}}}", "cfgGhosts": t["n_ghosts"],
        "cfgDisplacement": rf"\ensuremath{{10^{{{round(math.log10(t['displacement']))}}}}}",
        "cfgRenorm": t["renorm_every"], "cfgMonitorEvery": t["monitor_every"],
        "cfgReplicaFraction": (f"{rp['n_orbits']} orbits per pair" if rp.get("n_orbits")
                               else rf"{100 * rp['fraction']:g}\,\%"),
        "cfgReplicaCopies": rp["copies"],
        "cfgLongTurns": turns(lg["turns"]), "cfgLongChunk": turns(lg["chunk_turns"]),
        "cfgLongFraction": (f"{lg['n_pairs']} pairs" if lg.get("n_pairs")
                            else rf"{100 * lg['fraction_ab']:g}\,\%"),
        "cfgGoldTurns": turns(gd["turns"]), "cfgGoldChunk": turns(gd["chunk_turns"]),
        "cfgNGold": gd["n_pairs"],
        "cfgNBins": cfg["dataset"]["n_bins"],
        "cfgLgbmRounds": tr["lgbm_rounds"], "cfgEpochs": tr["net_epochs"],
        "cfgEnsemble": tr["net_ensemble"], "cfgBatchLines": tr["net_batch_lines"],
        "cfgDModel": tr["net_d_model"], "cfgLambdaDA": tr["net_lambda_da"],
        "cfgLR": rf"\num{{{tr['net_lr']:g}}}",
        "cfgTargetTurns": ", ".join(turns(x) for x in th["target_turns"]),
        "cfgChains": th["chains"], "cfgWarmup": th["warmup"], "cfgDraws": th["draws"],
        "cfgPrimaryModel": "Model~" + th.get("primary", "model4")[-1],
        "cfgAlpha": ev["conformal_alpha"], "cfgFAQuantile": ev["false_accept_quantile"],
        "cfgGoIBSMargin": ev["go_ibs_margin"], "cfgGoMAEFactor": ev["go_da_mae_over_floor"],
        "cfgGoCovTol": ev["go_coverage_tolerance"], "cfgGoTimeRatio": ev["go_timehead_ratio"],
        "cfgMaxDays": f"{cfg['compute']['max_days']:g}",
    }
    mod = read_json(res / "modulation.json")
    if mod:
        out["cfgModPeriod"] = turns(mod["period_turns"])
    spec = read_json(res / "dataset" / "transforms.json")
    if spec:
        out["cfgHorizons"] = ", ".join(rf"\num{{{h}}}" for h in spec["horizons"])
    pairs = read_parquet(res / "pairs.parquet")
    if pairs is not None:
        out["cfgNPairs"] = len(pairs)
        out["cfgNPairsAB"] = int((pairs.split != "ood").sum())
        out["cfgNPairsOOD"] = int((pairs.split == "ood").sum())
        out["cfgNLong"] = int(pairs["long"].sum())
        out["cfgNGold"] = int(pairs["gold"].sum())
    return [macro(k, v) for k, v in out.items()]


def meta_macros(res: Path) -> list[str]:
    prov = {}
    for f in ("report/metrics.json", "generation_summary.json", "report/E1.json",
              "aggregate/calibration.json", "modulation.json"):
        d = read_json(res / f)
        if d and "_provenance" in d:
            prov = d["_provenance"]
            break
    out = []
    if prov:
        out += [macro("IterPreset", tex_escape(prov.get("preset", ""))),
                macro("IterConfigHash", tex_escape(prov.get("config_hash", ""))),
                macro("IterStudyCommit", tex_escape(short_commit(prov.get("study_commit", "")))),
                macro("IterXtrackCommit", tex_escape(short_commit(prov.get("xtrack_commit", "")))),
                macro("IterContext", tex_escape(prov.get("context", "")))]
    recs = progress_records(res)
    if recs:
        start = min(r["start"] for r in recs)
        end = max(r["end"] for r in recs)
        fmt = "%Y-%m-%d %H:%M UTC"
        out.append(macro("IterRunDates",
                         f"{dt.datetime.fromtimestamp(start, dt.timezone.utc).strftime(fmt)} -- "
                         f"{dt.datetime.fromtimestamp(end, dt.timezone.utc).strftime(fmt)}"))
        out.append(macro("IterWallTime", duration(end - start)))
    return out


# ---------------------------------------------------------------- tables
def duration(seconds) -> str:
    seconds = int(round(seconds))
    d, rem = divmod(seconds, 86400)
    h, rem = divmod(rem, 3600)
    m, s = divmod(rem, 60)
    if d:
        return f"{d}\\,d {h}\\,h {m}\\,min"
    if h:
        return f"{h}\\,h {m}\\,min"
    if m:
        return f"{m}\\,min {s}\\,s"
    return f"{s}\\,s"


def progress_records(res: Path) -> list[dict]:
    recs = []
    for p in (res / "progress").glob("*/*.json"):
        d = read_json(p)
        if d and d.get("status") == "done":
            recs.append(d)
    try:  # the job records of the stages packed into the HDF5 archive
        from henonda import archive

        seen = {(d.get("stage"), d.get("id")) for d in recs}
        recs += [d for d in archive.progress_records(res)
                 if d.get("status") == "done" and (d.get("stage"), d.get("id")) not in seen]
    except ImportError:
        pass
    return recs


def table_compute(res: Path):
    recs = progress_records(res)
    if not recs:
        return None
    order = ["design", "modulation", "map_features", "coarse", "orbits", "labels", "replicas",
             "long", "gold", "dataset", "train", "aggregate", "timehead", "experiment", "report"]
    by = {}
    for r in recs:
        by.setdefault(r["stage"], []).append(r["seconds"])
    rows = []
    for st in sorted(by, key=lambda x: order.index(x) if x in order else 99):
        v = by[st]
        rows.append([tex_escape(st), num(len(v)), duration(sum(v)), duration(sum(v) / len(v)),
                     duration(max(v))])
    total = sum(sum(v) for v in by.values())
    rows.append([r"\textit{all jobs}", num(len(recs)), duration(total), "", ""])
    return tabular(["Stage", "Jobs", "Total", "Mean", "Max"], rows)


def table_pairs(res: Path):
    p = read_parquet(res / "pairs.parquet")
    if p is None:
        return None
    p = p.assign(group=[f if s != "ood" else o for f, s, o in zip(p.family, p.split, p.ood_family)])
    splits = ["train", "val", "cal", "test", "ood"]
    groups = sorted(p.group.unique(), key=lambda g: (len(g) > 1, g))
    rows = []
    for gname in groups:
        sub = p[p.group == gname]
        rows.append([tex_escape(gname)] + [num(int((sub.split == s).sum())) for s in splits]
                    + [num(int(sub["long"].sum())), num(int(sub["gold"].sum())), num(len(sub))])
    rows.append([r"\textit{total}"] + [num(int((p.split == s).sum())) for s in splits]
                + [num(int(p["long"].sum())), num(int(p["gold"].sum())), num(len(p))])
    return tabular(["Family", "Train", "Val", "Cal", "Test", "OOD", "Long", "Gold", "Total"], rows)


def table_dataset(res: Path):
    t = read_parquet(res / "dataset" / "targets.parquet")
    if t is None:
        return None
    rows = []
    for s in ["train", "val", "cal", "test", "ood"]:
        sub = t[t.split == s]
        if not len(sub):
            continue
        n = len(sub)
        valid = sub[~sub.early_lost]
        rows.append([s, num(n), num(float(sub.early_lost.mean())),
                     num(float(sub.event.mean())), num(float((~sub.event).mean())),
                     num(len(valid))])
    return tabular(["Split", "Orbits", "Lost before features", "Lost before label horizon",
                    "Censored", "Training-eligible"], rows)


def table_generation(res: Path):
    d = read_json(res / "generation_summary.json")
    if not d:
        return None
    rows = [[tex_escape(k), num(int(v))] for k, v in d["validated"].items()]
    return tabular(["Artifact", "Validated files"], rows)


def table_calibration(res: Path):
    c = read_json(res / "aggregate" / "calibration.json")
    if not c:
        return None
    rows = [[rf"$t_{{{i + 1}}} = \num{{{h}}}$", num(float(tk))]
            for i, (h, tk) in enumerate(zip(c["horizons"], c["temperatures"]))]
    rows.append([r"conformal half-width, angular DA", num(float(c["q_angle"]))])
    rows.append([r"conformal half-width, pair DA", num(float(c["q_pair"]))])
    rows.append([r"calibration lines / pairs", f"{c['n_cal_lines']} / {c['n_cal_pairs']}"])
    return tabular(["Horizon / quantity", "Temperature / value"], rows)


def table_bench(path: Path | None):
    b = read_json(path) if path else None
    if not b:
        return None
    rows = [[tex_escape(mode), num(float(v["orbit_turns_per_s"])), num(int(v["n_particles"])),
             num(int(v["processes"]))] for mode, v in b["best"].items()]
    return tabular(["Mode", "Orbit-turns/s", "Particles", "Processes"], rows)


def experiment_tables(res: Path) -> dict[str, str]:
    m = read_json(res / "report" / "metrics.json")
    if m:
        ex = m["experiments"]
    else:  # partial run: the experiments finished so far, without the go/no-go table
        ex = {}
        for key in ("E1", "E2", "E3", "E4", "E5", "E6", "E7"):
            d = read_json(res / "report" / f"{key}.json")
            if d:
                ex[key] = d["records"]
    out = {}
    for key, build in (("E1", None), ("E2", None), ("E5", None), ("E3", _table_e3),
                       ("E4", _table_e4), ("E6", _table_e6), ("E7", _table_e7)):
        if key not in ex:
            continue
        if build is None:
            value = {"E1": "ibs", "E2": "c_td", "E5": "spearman"}[key]
            cols, rows = pivot(ex[key], "model", "group", value)
            out[key] = tabular(["Model"] + [GROUP_NAMES[c] for c in cols], rows)
        else:
            out[key] = build(ex)
    if m:
        out["gonogo"] = tabular(["Criterion", "Value", "Threshold", "Status"],
                                [[pretty(g["criterion"]), pretty(g["value"]),
                                  pretty(g["threshold"]),
                                  r"\textbf{" + tex_escape(g["status"]) + "}"]
                                 for g in m["go_no_go"]],
                                align=r">{\raggedright\arraybackslash}p{5cm}"
                                      r">{\raggedright\arraybackslash}p{3.6cm}"
                                      r">{\raggedright\arraybackslash}p{3.6cm}l")
    return out


def _table_e3(ex):
    cols, rows = pivot(ex["E3"], "model", "group", "mae")
    _, ratio = pivot(ex["E3"], "model", "group", "mae_over_floor")
    floor = {r["group"]: (r["replica_floor"], r["grid_step"]) for r in ex["E3"]}
    rows = [[a[0]] + [f"{x} ({y})" for x, y in zip(a[1:], b[1:])] for a, b in zip(rows, ratio)]
    rows.append([r"\textit{replica floor / grid step}"]
                + [f"{num(floor[c][0])} / {num(floor[c][1])}" for c in cols])
    return tabular(["Model: MAE (MAE / max(floor, step))"] + [GROUP_NAMES[c] for c in cols], rows)


def _table_e4(ex):
    cols, rows = pivot(ex["E4"], "level", "group", "coverage", row_names={})
    _, width = pivot(ex["E4"], "level", "group", "mean_width", row_names={})
    return tabular(["Level: coverage (mean width)"] + [GROUP_NAMES[c] for c in cols],
                   [[a[0]] + [f"{x} ({y})" for x, y in zip(a[1:], b[1:])]
                    for a, b in zip(rows, width)])


def _table_e6(ex):
    cols, rows = pivot(ex["E6"], "model", "group", "false_accept_rate")
    _, fa = pivot(ex["E6"], "model", "group", "false_accepts")
    _, bad = pivot(ex["E6"], "model", "group", "n_bad")
    return tabular(["Model: rate (accepted / bad)"] + [GROUP_NAMES[c] for c in cols],
                   [[a[0]] + [f"{x} ({y}/{z})" for x, y, z in zip(a[1:], b[1:], c_[1:])]
                    for a, b, c_ in zip(rows, fa, bad)])


def _table_e7(ex):
    method_names = {"model": "model fit", "comparator": "comparator"}
    recs = [{**r, "row": (f"Model {r['da_model'][-1]}, {method_names.get(r['method'], r['method'])}, "
                          + (turns(r["target_turn"]) if r["target_turn"] else "--"))}
            for r in ex["E7"]]
    cols, rows = pivot(recs, "row", "group", "median_rel_error", row_names=None)
    _, cov = pivot(recs, "row", "group", "coverage_90", row_names=None)
    rows = [[a[0]] + [f"{x} ({y})" for x, y in zip(a[1:], b[1:])] for a, b in zip(rows, cov)]
    return tabular(["DA model, method, turn: error (coverage)"]
                   + [GROUP_NAMES[c] for c in cols], rows)


# ---------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("results", type=Path, help="results/<preset> directory")
    ap.add_argument("iteration", type=Path, help="report/iterations/<name> directory")
    ap.add_argument("--bench", type=Path, help="bench.json (default: <results>/bench.json)")
    ap.add_argument("--init", action="store_true", help="create the iteration from _skeleton")
    args = ap.parse_args(argv)
    res, it = args.results, args.iteration
    if not res.is_dir():
        sys.exit(f"no results directory {res}")
    if not it.exists():
        if not args.init:
            sys.exit(f"{it} does not exist (use --init to create it from the skeleton)")
        shutil.copytree(REPORT / "iterations" / "_skeleton", it, ignore=shutil.ignore_patterns(
            "*.aux", "*.cit", "*.fdb_latexmk", "*.fls", "*.log", "*.out", "*.toc",
            "*.bbl", "*.blg", "*.synctex.gz", "*.pdf"))
    out = it / "results"
    out.mkdir(parents=True, exist_ok=True)
    written = []

    def write(name, text):
        if text:
            (out / f"{name}.tex").write_text(f"% generated by report/tools/results_to_tex.py from {res}\n"
                                             + text)
            written.append(name)

    lines = [f"% generated by report/tools/results_to_tex.py from {res} on "
             f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M} UTC"]
    lines += meta_macros(res)
    cfg_path = res / "config.resolved.yaml"
    if cfg_path.exists():
        import yaml

        lines += config_macros(yaml.safe_load(cfg_path.read_text()), res)
    write("auto-macros", "\n".join(lines) + "\n")
    write("pairs", table_pairs(res))
    write("dataset", table_dataset(res))
    write("generation", table_generation(res))
    write("calibration", table_calibration(res))
    write("compute", table_compute(res))
    write("bench", table_bench(args.bench or (res / "bench.json")))
    for name, text in experiment_tables(res).items():
        write(name, text)
    print(f"wrote {len(written)} files to {out}: {', '.join(written)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
