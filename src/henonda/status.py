"""Pipeline status: progress per stage, running and interrupted jobs, ETA.

``henonda status --config configs/full.yaml [--watch 300]`` reads only the
results directory: finished outputs, the job records of
``results/<preset>/progress/`` (written by every ``henonda stage`` call) and
the tracking checkpoints of ``results/<preset>/ckpt/`` (turn reached, wall time
spent). The ETA of a stage is (remaining jobs - partial progress) x the mean
duration of its finished jobs; stages without a finished job use
``estimate.json`` (from ``henonda estimate --out``) when given. The pipeline
ETA divides the remaining work by the number of parallel job slots and
ignores dependencies, so it is a rough guide.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from henonda.config import StudyConfig
from henonda.io import exists as io_exists
from henonda.progress import fmt_duration, read_records

MODELS = ("fli_threshold", "lightgbm", "knob", "knob_seed", "survnet")
EXPERIMENTS = tuple(f"E{i}" for i in range(1, 8))
# stage name in estimate.json -> stage name here
ESTIMATE_STAGES = {"coarse": "coarse", "features": "orbits", "labels": "labels",
                   "replicas": "replicas", "long": "long", "gold": "gold"}


@dataclass
class StageStatus:
    name: str
    total: int
    done: int
    partial: float = 0.0  # sum of the progress fractions of unfinished checkpointed jobs
    failed: int = 0
    mean_s: float | None = None
    source: str = ""
    running: list = field(default_factory=list)  # (id, fraction, spent_s, eta_s, age_s)

    @property
    def remaining_s(self) -> float | None:
        left = self.total - self.done - self.partial
        if left <= 0:
            return 0.0
        return None if self.mean_s is None else left * self.mean_s


def _stage_specs(cfg: StudyConfig, pairs):
    from henonda.stages import timehead_configs

    all_p = list(pairs.pair_id)
    long_p = list(pairs[pairs["long"]].pair_id)
    gold_p = list(pairs[pairs["gold"]].pair_id)
    return [
        ("design", ["design"], lambda i: "pairs.parquet"),
        ("modulation", ["modulation"], lambda i: "modulation.json"),
        ("map_features", ["map_features"], lambda i: "map_features.parquet"),
        ("coarse", all_p, lambda i: f"coarse/{i}.npz"),
        ("orbits", all_p, lambda i: f"orbits/{i}.parquet"),
        ("labels", all_p, lambda i: f"labels/{i}.npz"),
        ("replicas", all_p, lambda i: f"replicas/{i}.npz"),
        ("long", long_p, lambda i: f"long/{i}.npz"),
        ("gold", gold_p, lambda i: f"gold/{i}.npz"),
        ("dataset", ["dataset"], lambda i: "dataset/targets.parquet"),
        ("train", list(MODELS), lambda i: f"predictions/{i}.parquet"),
        ("aggregate", ["aggregate"], lambda i: "aggregate/pair_da.parquet"),
        ("timehead", timehead_configs(pairs), lambda i: f"timehead/configs/{i}.parquet"),
        ("experiment", list(EXPERIMENTS), lambda i: f"report/{i}.json"),
        ("report", ["report"], lambda i: "report/report.md"),
    ]


def _checkpoint_progress(path: Path):
    from henonda.io import read_npz

    try:
        d = read_npz(path)
    except Exception:
        return None
    alive = d["state"] > 0
    turn = int(d["at_turn"][alive].max()) if alive.any() else int(d["target_turn"])
    first, target = int(d.get("first_turn", 0)), int(d["target_turn"])
    frac = (turn - first) / max(target - first, 1)
    spent = float(d.get("elapsed_s", np.nan))
    eta = spent * (1 - frac) / frac if frac > 0 and np.isfinite(spent) else None
    return frac, spent, eta, time.time() - path.stat().st_mtime


def pipeline_status(cfg: StudyConfig, slots: int | None = None, estimate_path=None) -> dict:
    from henonda.design import build_pairs

    root = cfg.results_dir
    pairs = build_pairs(cfg)
    records = read_records(root)
    by_stage: dict[str, list[dict]] = {}
    for r in records:
        by_stage.setdefault(r["stage"], []).append(r)
    est = None
    if estimate_path and Path(estimate_path).exists():
        from henonda.io import read_json

        e = read_json(estimate_path)
        est = {row["stage"]: row["hours"] * 3600 for row in e.get(cfg.name, e.get("full", {})).get("rows", [])}
    out = []
    for name, ids, path_of in _stage_specs(cfg, pairs):
        exists = [io_exists(root / path_of(i)) for i in ids]
        st = StageStatus(name, len(ids), int(sum(exists)))
        recs = [r for r in by_stage.get(name, []) if r.get("status") == "done"]
        failed_ids = {r["id"] for r in by_stage.get(name, []) if r.get("status") == "failed"}
        st.failed = sum(1 for i, ok in zip(ids, exists) if not ok and i in failed_ids)
        if recs:
            st.mean_s = float(np.mean([r["seconds"] for r in recs]))
            st.source = f"mean of {len(recs)} finished"
        elif est is not None and name in ESTIMATE_STAGES.values():
            key = [k for k, v in ESTIMATE_STAGES.items() if v == name][0]
            if key in est and ids:
                st.mean_s = est[key] / len(ids)
                st.source = "estimate.json"
        if name in ("labels", "replicas", "long", "gold"):
            for i, ok in zip(ids, exists):
                ck = root / "ckpt" / name / i / "ckpt.npz"
                if not ok and ck.exists():
                    prog = _checkpoint_progress(ck)
                    if prog is not None:
                        st.partial += prog[0]
                        st.running.append((i, *prog))
                        if st.mean_s is None and prog[2] is not None:
                            st.mean_s = (prog[1] + prog[2])
                            st.source = "running checkpoint"
        out.append(st)
    slots = slots or max(1, cfg.compute.cores_target // max(1, cfg.compute.omp_threads))
    total = sum(s.total for s in out)
    done = sum(s.done for s in out)
    rem = [s.remaining_s for s in out]
    unknown = [s.name for s, r in zip(out, rem) if r is None]
    work = sum(r for r in rem if r is not None)
    starts = [r["start"] for r in records]
    return {"preset": cfg.name, "results": str(root), "stages": out, "jobs_total": total,
            "jobs_done": done, "slots": slots, "remaining_work_s": work,
            "eta_s": work / slots, "unknown": unknown,
            "elapsed_s": time.time() - min(starts) if starts else None,
            "now": time.strftime("%Y-%m-%d %H:%M:%S")}


def format_status(s: dict) -> str:
    lines = [f"henonda status: preset {s['preset']} ({s['results']}) at {s['now']}",
             f"{'stage':14s} {'done':>11s} {'partial':>8s} {'failed':>6s} {'per job':>12s} "
             f"{'work left':>12s}  basis"]
    for st in s["stages"]:
        rem = st.remaining_s
        lines.append(f"{st.name:14s} {st.done:5d}/{st.total:<5d} {st.partial:8.2f} {st.failed:6d} "
                     f"{fmt_duration(st.mean_s):>12s} {fmt_duration(rem):>12s}  {st.source}")
    running = [(st.name, r) for st in s["stages"] for r in st.running]
    if running:
        lines.append("checkpointed tracking jobs (running, or interrupted if not updated for long):")
        for name, (i, frac, spent, eta, age) in sorted(running, key=lambda x: -x[1][1])[:20]:
            lines.append(f"  {name:8s} {i:22s} {100 * frac:5.1f}%  spent {fmt_duration(spent)}, "
                         f"left ~{fmt_duration(eta)}, checkpoint updated {fmt_duration(age)} ago")
        if len(running) > 20:
            lines.append(f"  ... and {len(running) - 20} more")
    pct = 100 * s["jobs_done"] / max(s["jobs_total"], 1)
    if s["unknown"] and s["remaining_work_s"] == 0:
        eta = "unknown (no finished job yet)"
    elif s["unknown"]:
        eta = f"~{fmt_duration(s['eta_s'])} + stages without timing ({', '.join(s['unknown'])})"
    else:
        eta = f"~{fmt_duration(s['eta_s'])}"
    lines.append(f"jobs: {s['jobs_done']}/{s['jobs_total']} done ({pct:.1f}%), "
                 f"elapsed {fmt_duration(s['elapsed_s'])}, ETA {eta} with {s['slots']} parallel "
                 "slots (rough: dependencies ignored)")
    return "\n".join(lines)
